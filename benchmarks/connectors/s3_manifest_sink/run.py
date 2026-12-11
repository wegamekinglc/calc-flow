"""Compare rebuilding a staged S3 epoch with manifest recovery from its checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import subprocess  # nosec B404
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from urllib.parse import quote
from uuid import uuid4

from benchmarks.connectors.batch_s3.fixture import (
    VERSIONING,
    checked_endpoint,
    request,
)
from benchmarks.connectors.batch_s3.run import (
    BUDGET,
    INVOCATION,
    PAIRS,
    ROUNDS,
    identity,
    observe,
    save,
    source_manifest,
)
from benchmarks.connectors.s3_manifest_sink.probe import (
    PublicationProbe,
    publication_proxy,
)
from benchmarks.connectors.s3_manifest_sink.verify import ROWS, verify
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import require_executable, sha256_file

ARMS = ("rebuild", "recover")
SOURCE_FILES = (
    "benchmarks/connectors/s3_manifest_sink/probe.py",
    "benchmarks/connectors/s3_manifest_sink/run.py",
    "benchmarks/connectors/s3_manifest_sink/verify.py",
)


@dataclass(frozen=True)
class Workload:
    binary: Path
    cpu: str
    output: Path
    bucket: str
    deadline: float


def project(bucket: str, prefix: str, endpoint: str) -> dict:
    return {
        "binding": "output",
        "connector": {
            "provider": "calc-flow-connectors",
            "name": "s3",
            "version": "1.0.0",
        },
        "format": {"name": "parquet", "version": "1"},
        "options": {
            "bucket": bucket,
            "endpoint": endpoint,
            "prefix": prefix,
            "lineage": "manifest-benchmark",
        },
        "secrets": {
            "access_key_id": {
                "resolver": "environment",
                "key": "S3_TEST_ACCESS_KEY_ID",
            },
            "secret_access_key": {
                "resolver": "environment",
                "key": "S3_TEST_SECRET_ACCESS_KEY",
            },
        },
        "delivery": "exactly_once",
    }


def invoke(
    workload: Workload, case: Path, arm: str, marker: Path
) -> tuple[float, float]:
    usage = case / f"{arm}-usage.csv"
    argv = [
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage),
        require_executable("taskset"),
        "-c",
        workload.cpu,
        str(workload.binary),
        arm,
        str(case / "project.json"),
        str(case / "pre_commit.json"),
        str(case / "ready"),
    ]
    started = time.monotonic()
    deadline = min(started + INVOCATION, workload.deadline)
    with (
        (case / f"{arm}-stdout.log").open("w") as stdout,
        (case / f"{arm}-stderr.log").open("w") as stderr,
        subprocess.Popen(  # nosec B603  # nosemgrep
            argv,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        ) as process,
    ):
        visible = observe(process, marker, started, deadline)
    return started, visible


def prepare(workload: Workload, observer: PublicationProbe, case: Path) -> None:
    case.mkdir()
    definition = project(workload.bucket, case.name, observer.endpoint)
    save(case / "project.json", definition)
    invoke(workload, case, "prepare", case / "pre_commit.json")
    observer.take_reads()


def write_stats(case: Path, arm: str, requests: list[dict]) -> dict:
    user, system, rss = (case / f"{arm}-usage.csv").read_text().strip().split(",")
    creates = conditional_puts(requests)
    return {
        "worker_cpu_seconds": float(user) + float(system),
        "worker_peak_rss_bytes": int(rss) * 1024,
        "put_request_bytes": sum(item["request_bytes"] for item in creates),
        "get_response_bytes": sum(
            item["response_bytes"] for item in requests if item["method"] == "GET"
        ),
        "http_requests": requests,
    }


def conditional_puts(requests: list[dict]) -> list[dict]:
    creates = [request for request in requests if request["method"] == "PUT"]
    if not creates or any(request["conditional"] != "*" for request in creates):
        raise ValueError("a publication request did not use create-only semantics")
    return creates


def sample(workload: Workload, observer: PublicationProbe, arm: str, name: str) -> dict:
    case = workload.output / name
    prepare(workload, observer, case)
    start, visible = invoke(workload, case, arm, case / "ready")
    requests = observer.take_reads()
    verified = verify(workload.bucket, name, case)
    drain = time.monotonic() - start
    if time.monotonic() >= min(start + INVOCATION, workload.deadline):
        raise TimeoutError("independent manifest readback exceeded its budget")
    return {
        "first_visible_seconds": visible,
        "verified_drain_seconds": drain,
        **write_stats(case, arm, requests),
        **verified,
    }


def check_lost_reply(workload: Workload, observer: PublicationProbe) -> dict:
    case = workload.output / "lost-reply"
    prepare(workload, observer, case)
    observer.lose_manifest = True
    invoke(workload, case, "recover", case / "ready")
    if observer.lost_manifest_replies != 1:
        raise ValueError("the successful manifest response was not lost as intended")
    initial = verify(workload.bucket, case.name, case)
    proof = json.loads((case / "pre_commit.json").read_bytes())
    first = proof["parts"][0]
    request(
        "PUT",
        f"{workload.bucket}/{quote(first['key'])}",
        "--data-binary",
        "replacement",
    )
    after_overwrite = verify(workload.bucket, case.name, case)
    if initial != after_overwrite:
        raise ValueError("overwriting a part changed the published manifest snapshot")
    requests = observer.take_reads()
    puts = conditional_puts(requests)
    if len(puts) != 1 or not puts[0]["lost_response"]:
        raise ValueError(
            "the publisher issued a second PUT after the lost manifest response"
        )
    return {"readback": after_overwrite, "publication_requests": requests}


def summarize(rounds: list[list[dict]]) -> dict:
    keys = (
        "first_visible_seconds",
        "verified_drain_seconds",
        "worker_cpu_seconds",
        "worker_peak_rss_bytes",
        "put_request_bytes",
        "get_response_bytes",
    )
    medians = {
        arm: {
            key: median(pair[arm][key] for round_ in rounds for pair in round_)
            for key in keys
        }
        for arm in ARMS
    }
    metric = "verified_drain_seconds"
    return {
        "medians": medians,
        "paired_drain_intervals": [
            paired_round(
                [pair["rebuild"][metric] for pair in round_],
                [pair["recover"][metric] for pair in round_],
            )
            for round_ in rounds
        ],
    }


def measure(workload: Workload, observer: PublicationProbe, report: dict) -> None:
    report["lost_reply"] = check_lost_reply(workload, observer)
    report["warmup"] = {
        arm: sample(workload, observer, arm, f"warmup-{arm}") for arm in ARMS
    }
    for number in range(ROUNDS):
        round_ = []
        report["rounds"].append(round_)
        for index in range(PAIRS):
            pair = {}
            round_.append(pair)
            order = ARMS[::-1] if (number + index) % 2 else ARMS
            for arm in order:
                pair[arm] = sample(
                    workload, observer, arm, f"run-{number}-{index}-{arm}"
                )
                save(workload.output / "results.json", report)
    report["summary"] = summarize(report["rounds"])


def run(binary: Path, service: Path, cpu: str, output: Path) -> None:
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "incomplete",
        "rounds": [],
        "parameters": {
            "worker_cpu": cpu,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
            "rows": ROWS,
            "rounds": ROUNDS,
            "pairs_per_round": PAIRS,
            "budget_seconds": BUDGET,
            "invocation_seconds": INVOCATION,
        },
    }
    try:
        metadata = identity(binary, service)
        report["environment"] = metadata
        manifest = source_manifest(*SOURCE_FILES)
        path = output / "source-sha256.json"
        save(path, manifest)
        metadata["sha256"]["source_manifest"] = sha256_file(path)
        bucket = f"calc-flow-sink-{uuid4().hex[:16]}"
        request("PUT", bucket)
        request("PUT", f"{bucket}?versioning", "--data-binary", VERSIONING)
        workload = Workload(binary, cpu, output, bucket, started + BUDGET)
        with publication_proxy(checked_endpoint()) as observer:
            measure(workload, observer, report)
        if (
            source_manifest(*SOURCE_FILES) != manifest
            or sha256_file(binary) != metadata["sha256"]["worker"]
        ):
            raise RuntimeError("benchmark source or worker changed")
        if time.monotonic() >= workload.deadline:
            raise TimeoutError("benchmark exceeded its total budget")
        report["status"] = "complete"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = str(error)
        raise
    finally:
        report["elapsed_wall_seconds"] = time.monotonic() - started
        save(output / "results.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--service", type=Path, required=True)
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.binary.resolve(), args.service.resolve(), args.cpu, args.output.resolve())


if __name__ == "__main__":
    main()
