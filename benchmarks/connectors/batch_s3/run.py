"""Measure version-pinned S3 Parquet projection against a complete object scan."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import signal
import statistics
import subprocess  # nosec B404
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from benchmarks.connectors.batch_s3.fixture import (
    ROWS,
    ROWS_PER_GROUP,
    checked_endpoint,
    populate,
)
from benchmarks.connectors.batch_s3.probe import Probe, proxy
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import command_output, require_executable, sha256_file

BUDGET = 600
INVOCATION = 20
ROUNDS = 2
PAIRS = 10
POLL_SECONDS = 0.002
ARMS = ("full", "projected")


def project(binding: dict[str, str], endpoint: str) -> dict:
    schema = [
        {"name": "id", "data_type": "int64", "nullable": False},
        {"name": "payload", "data_type": "string", "nullable": False},
    ]
    return {
        "format_version": 3,
        "id": "batch-s3-projection",
        "name": "batch-s3-projection",
        "runtime": {
            "mode": "batch",
            "options": {"max_rows": ROWS, "timeout_seconds": 15},
        },
        "graph": {
            "name": "batch-s3-projection",
            "nodes": [
                {
                    "id": "selected",
                    "operator": {"kind": "expression", "select": ["id"]},
                }
            ],
        },
        "sources": [
            {
                "binding": "input",
                "connector": {
                    "provider": "calc-flow-connectors",
                    "name": "s3",
                    "version": "1.0.0",
                },
                "format": {"name": "parquet", "version": "1"},
                "schema": schema,
                "options": {
                    **{key: binding[key] for key in ("bucket", "key", "version_id")},
                    "endpoint": endpoint,
                    "max_batch_rows": 2048,
                    "max_batch_bytes": 16 * 1024 * 1024,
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
            }
        ],
    }


@dataclass(frozen=True)
class Workload:
    binary: Path
    output: Path
    cpu: str
    deadline: float
    expected: pa.Table
    version: str
    first_ready_suffix: str | None = None


def save(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def observe(process, destination: Path, start: float, deadline: float) -> float:
    visible = None
    try:
        while time.monotonic() < deadline:
            if visible is None and destination.is_file():
                visible = time.monotonic() - start
            status = process.poll()
            if status is not None:
                return finished(status, destination, visible, start)
            time.sleep(POLL_SECONDS)
        raise TimeoutError("S3 scan exceeded its invocation budget")
    finally:
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=INVOCATION)


def finished(status: int, path: Path, visible: float | None, start: float) -> float:
    if status != 0:
        raise RuntimeError(f"S3 worker failed with exit code {status}")
    if visible is not None:
        return visible
    if path.is_file():
        return time.monotonic() - start
    raise RuntimeError("S3 worker finished without a valid publication")


def check_reads(reads: list[dict], version: str) -> int:
    require_version(reads, version)
    gets = [row for row in reads if row["method"] == "GET"]
    if not gets or any(row["status"] != 206 or row["range"] is None for row in gets):
        raise ValueError("the scan did not use bounded S3 ranged GETs exclusively")
    return sum(row["response_bytes"] for row in gets)


def require_version(reads: list[dict], version: str) -> None:
    if not reads or any(row["version_id"] != version for row in reads):
        raise ValueError("an S3 request omitted or changed the pinned version")


def run_once(workload: Workload, observer: Probe, arm: str, name: str) -> dict:
    case = workload.output / name
    case.mkdir()
    destination = case / "result.parquet"
    usage = case / "usage.csv"
    first = (
        destination.with_suffix(workload.first_ready_suffix)
        if workload.first_ready_suffix is not None
        else destination
    )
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
        str(workload.output / "project.json"),
        str(destination),
    ]
    observer.take_reads()
    started = time.monotonic()
    deadline = min(workload.deadline, started + INVOCATION)
    with (
        (case / "stdout.json").open("w") as stdout,
        (case / "stderr.log").open("w") as stderr,
        subprocess.Popen(  # nosec B603  # nosemgrep
            argv,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        ) as process,
    ):
        visible = observe(process, first, started, deadline)
    actual = pq.ParquetFile(destination).read()
    if not actual.equals(workload.expected, check_metadata=True):
        raise ValueError(f"{name}: readback differs from the pinned PyArrow oracle")
    drain = time.monotonic() - started
    if time.monotonic() >= deadline:
        raise TimeoutError(
            f"{name}: independent readback exceeded its invocation budget"
        )
    return observation(workload, case, observer.take_reads(), visible, drain)


def observation(
    workload: Workload, case: Path, reads: list[dict], visible: float, drain: float
) -> dict:
    byte_count = check_reads(reads, workload.version)
    user, system, rss = (case / "usage.csv").read_text().strip().split(",")
    (case / "result.parquet").unlink()
    return {
        "first_visible_seconds": visible,
        "verified_drain_seconds": drain,
        "worker_cpu_seconds": float(user) + float(system),
        "worker_peak_rss_bytes": int(rss) * 1024,
        "s3_response_bytes": byte_count,
        "verified_rows": workload.expected.num_rows,
        "http_requests": reads,
    }


def samples(
    workload: Workload, observer: Probe, report: dict, arms: tuple[str, str] = ARMS
) -> None:
    for number in range(ROUNDS):
        round_ = []
        report["rounds"].append(round_)
        for index in range(PAIRS):
            pair = {}
            round_.append(pair)
            order = arms[::-1] if (number + index) % 2 else arms
            for arm in order:
                pair[arm] = run_once(
                    workload, observer, arm, f"run-{number}-{index}-{arm}"
                )
                save(workload.output / "results.json", report)


def median(rounds: list[list[dict]], arm: str) -> dict:
    observed = [pair[arm] for round_ in rounds for pair in round_]
    keys = (
        "first_visible_seconds",
        "verified_drain_seconds",
        "worker_cpu_seconds",
        "worker_peak_rss_bytes",
        "s3_response_bytes",
    )
    return {key: statistics.median(item[key] for item in observed) for key in keys}


def summary(rounds: list[list[dict]]) -> dict:
    metric = "verified_drain_seconds"
    intervals = [
        paired_round(
            [pair["full"][metric] for pair in round_],
            [pair["projected"][metric] for pair in round_],
        )
        for round_ in rounds
    ]
    timings = {arm: median(rounds, arm) for arm in ARMS}
    return {
        "paired_drain_intervals": intervals,
        "medians": timings,
        "projected_transfer_reduced": (
            timings["projected"]["s3_response_bytes"]
            < timings["full"]["s3_response_bytes"]
        ),
    }


def source_manifest(*extra_sources: str) -> dict[str, str]:
    tracked = command_output(
        [
            require_executable("git"),
            "ls-files",
            "-z",
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "crates/calc-flow/Cargo.toml",
            "crates/calc-flow/src",
            "crates/calc-flow-connectors",
            "benchmarks/connectors/batch_s3/fixture.py",
            "benchmarks/connectors/batch_s3/probe.py",
            "benchmarks/connectors/batch_s3/run.py",
            *extra_sources,
        ],
        timeout=15,
    )
    return {name: sha256_file(Path(name)) for name in tracked.split("\0") if name}


def identity(binary: Path, service: Path) -> dict:
    return {
        "git_sha": command_output(
            [require_executable("git"), "rev-parse", "HEAD"], timeout=15
        ),
        "rustc": command_output([require_executable("rustc"), "--version"], timeout=15),
        "service": command_output([str(service), "--version"], timeout=15),
        "host": platform.uname()._asdict(),
        "python": platform.python_version(),
        "pyarrow": pa.__version__,
        "sha256": {"worker": sha256_file(binary), "service": sha256_file(service)},
    }


def measure(workload: Workload, observer: Probe, report: dict) -> None:
    report["warmup"] = {
        arm: run_once(workload, observer, arm, f"warmup-{arm}") for arm in ARMS
    }
    samples(workload, observer, report)
    report["summary"] = summary(report["rounds"])
    if time.monotonic() >= workload.deadline:
        raise TimeoutError("measurement exceeded the total budget")


def run(binary: Path, output: Path, cpu: str, service: Path) -> None:
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "incomplete",
        "rounds": [],
        "parameters": {
            "worker_cpu": cpu,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
            "input_rows": ROWS,
            "rows_per_group": ROWS_PER_GROUP,
            "rounds": ROUNDS,
            "pairs_per_round": PAIRS,
            "budget_seconds": BUDGET,
            "invocation_seconds": INVOCATION,
        },
    }
    try:
        report["environment"] = identity(binary, service)
        manifest = source_manifest()
        source_path = output / "source-sha256.json"
        save(source_path, manifest)
        hashes = report["environment"]["sha256"]
        hashes["source_manifest"] = sha256_file(source_path)
        binding = populate(output, wide=True)
        original = output / "original.parquet"
        expected = pq.ParquetFile(original).read(columns=["id"])
        report["fixture"] = {
            **binding,
            "sha256": sha256_file(original),
            "bytes": original.stat().st_size,
        }
        with proxy(checked_endpoint()) as observer:
            plan_path = output / "project.json"
            save(plan_path, project(binding, observer.endpoint))
            hashes["project"] = sha256_file(plan_path)
            workload = Workload(
                binary, output, cpu, started + BUDGET, expected, binding["version_id"]
            )
            measure(workload, observer, report)
        if (
            source_manifest() != manifest
            or sha256_file(binary) != report["environment"]["sha256"]["worker"]
        ):
            raise RuntimeError("the benchmark source tree or executable changed")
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", required=True)
    args = parser.parse_args()
    run(
        args.binary.resolve(strict=True),
        args.output.resolve(),
        args.cpu,
        args.service.resolve(strict=True),
    )


if __name__ == "__main__":
    main()
