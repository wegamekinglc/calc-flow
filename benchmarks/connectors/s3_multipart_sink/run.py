"""Measure conditional direct PUT and multipart uploads of a matched Parquet epoch."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess  # nosec B404
import time
from functools import cache
from pathlib import Path
from statistics import median
from urllib.parse import quote, urlencode
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq

from benchmarks.connectors.batch_s3.fixture import VERSIONING, checked_endpoint, request
from benchmarks.connectors.batch_s3.run import (
    BUDGET,
    INVOCATION,
    PAIRS,
    ROUNDS,
    identity,
    save,
    source_manifest,
)
from benchmarks.connectors.s3_manifest_sink.probe import PublicationProbe
from benchmarks.connectors.s3_manifest_sink.run import Workload, invoke, project
from benchmarks.connectors.s3_manifest_sink.verify import header
from benchmarks.connectors.s3_multipart_sink.regressions import (
    ReviewProbe,
    cancelled_write,
    change_bytes,
    expect_missing,
    prove_conflict,
    prove_winner,
    race_payload,
    reject_staging,
    review_proxy,
)
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import sha256_file

ARMS = ("direct", "multipart")
SOURCES = (
    "benchmarks/connectors/s3_manifest_sink/probe.py",
    "benchmarks/connectors/s3_manifest_sink/run.py",
    "benchmarks/connectors/s3_manifest_sink/verify.py",
    "benchmarks/connectors/s3_multipart_sink/run.py",
    "benchmarks/connectors/s3_multipart_sink/regressions.py",
)
PART_BYTES = 5 * 1024 * 1024
ROWS = 6


@cache
def expected_payloads() -> tuple[bytes, ...]:
    """Compute the six SplitMix64 rows once, during the lost-completion preflight."""
    # The worker advances once at initialization and once before each word.
    # Compute each position directly, with wrapping arithmetic and LE output.
    positions = np.arange(2, 2 + 1024 * 1024 // 8, dtype=np.uint64)
    offsets = positions * np.uint64(0x9E3779B97F4A7C15)
    rows = []
    for seed in range(ROWS):
        words = offsets + seed
        words = (words ^ (words >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        words = (words ^ (words >> 27)) * np.uint64(0x94D049BB133111EB)
        rows.append((words ^ (words >> 31)).astype("<u8", copy=False).tobytes())
    return tuple(rows)


def prepare(
    workload: Workload, observer: PublicationProbe, name: str, arm: str
) -> Path:
    case = workload.output / name
    case.mkdir()
    binding = project(workload.bucket, name, observer.endpoint)
    if arm == "multipart":
        binding["options"].update(
            multipart_threshold_bytes=PART_BYTES + 1, multipart_part_bytes=PART_BYTES
        )
    save(case / "project.json", binding)
    observer.take_reads()
    return case


def verified_part(bucket: str, case: Path, part: dict) -> int:
    identity = part["object"]
    query = urlencode({"versionId": identity["version_id"]})
    destination = case / "part.parquet"
    headers = request(
        "GET", f"{bucket}/{quote(part['key'])}?{query}", output=destination
    )
    if header(headers, "x-amz-version-id") != identity["version_id"]:
        raise ValueError("independent read reached a different part version")
    if header(headers, "etag") != identity["etag"]:
        raise ValueError("independent read reached a different ETag")
    if (
        destination.stat().st_size != identity["bytes"]
        or sha256_file(destination) != part["sha256"]
    ):
        raise ValueError("independent read differs from the staged part identity")
    values = pq.ParquetFile(destination).read()["payload"].to_pylist()
    if tuple(values) != expected_payloads():
        raise ValueError(
            "the manifested Parquet bytes differ from the independent oracle"
        )
    destination.unlink()
    return len(values)


def verify(workload: Workload, case: Path) -> dict:
    output = case / "manifest.json"
    key = f"{workload.bucket}/{case.name}/epochs/{1:020}/manifest.json"
    headers = request("GET", key, output=output)
    manifest = json.loads(output.read_bytes())
    expected = json.loads((case / "pre_commit.json").read_bytes())
    if manifest != expected or len(manifest["parts"]) != 1:
        raise ValueError("published manifest differs from the one-part checkpoint")
    part = manifest["parts"][0]
    rows = verified_part(workload.bucket, case, part)
    return {
        "manifest_version": header(headers, "x-amz-version-id"),
        "verified_rows": rows,
        "part": part,
    }


def validate_wire(arm: str, events: list[dict]) -> None:
    if arm == "direct":
        prove_direct_puts(events)
    else:
        prove_two_parts(events)
        prove_signed_completion(events)


def prove_direct_puts(events: list[dict]) -> None:
    creates = [event for event in events if event["method"] == "PUT"]
    if len(creates) != 2 or any(item["conditional"] != "*" for item in creates):
        raise ValueError("direct staging did not perform two create-only PUTs")


def prove_two_parts(events: list[dict]) -> None:
    uploads = sorted(
        (event["part_number"], event["request_bytes"])
        for event in events
        if event.get("part_number") is not None
    )
    if len(uploads) != 2 or uploads[0] != ("1", PART_BYTES):
        raise ValueError("multipart staging lacked a full first part")
    last, size = uploads[1]
    if last != "2" or not 0 < size <= PART_BYTES:
        raise ValueError("multipart staging lacked a legal final part")


def prove_signed_completion(events: list[dict]) -> None:
    completions = [
        event
        for event in events
        if event["method"] == "POST" and event["conditional"] == "*"
    ]
    if len(completions) != 1 or not completions[0]["conditional_signed"]:
        raise ValueError("completion lacked its signed create-only precondition")


def sample(workload: Workload, observer: PublicationProbe, arm: str, name: str) -> dict:
    case = prepare(workload, observer, name, arm)
    start, visible = invoke(workload, case, "publish-large", case / "ready")
    events = observer.take_reads()
    validate_wire(arm, events)
    verification = verify(workload, case)
    drain = time.monotonic() - start
    if time.monotonic() >= min(start + INVOCATION, workload.deadline):
        raise TimeoutError("independent multipart readback exceeded its budget")
    user, system, rss = (
        (case / "publish-large-usage.csv").read_text().strip().split(",")
    )
    return {
        "first_visible_seconds": visible,
        "verified_drain_seconds": drain,
        "worker_cpu_seconds": float(user) + float(system),
        "worker_peak_rss_bytes": int(rss) * 1024,
        "put_request_bytes": sum(
            item["request_bytes"] for item in events if item["method"] == "PUT"
        ),
        "http_requests": events,
        **verification,
    }


def lost_completion(workload: Workload, observer: PublicationProbe) -> dict:
    observer.lose_completion = True
    result = sample(workload, observer, "multipart", "lost-complete")
    events = result["http_requests"]
    if observer.lost_completions != 1 or any(
        event["method"] == "DELETE" for event in events
    ):
        raise ValueError("ambiguous completion was repeated or aborted")
    if not any(
        event["method"] == "GET"
        and event["version_id"] == result["part"]["object"]["version_id"]
        for event in events
    ):
        raise ValueError("completion ambiguity was not resolved with a pinned read")
    key = result["part"]["key"]
    request("PUT", f"{workload.bucket}/{quote(key)}", "--data-binary", "replacement")
    if verify(workload, workload.output / "lost-complete")["part"] != result["part"]:
        raise ValueError(
            "replacing the latest staged part changed the authoritative version"
        )
    return result


def test_owned_abort(
    workload: Workload, observer: PublicationProbe, completed: dict
) -> list[dict]:
    case = prepare(workload, observer, "failed-upload", "multipart")
    key = completed["part"]["key"].replace("lost-complete/", f"{case.name}/", 1)
    unrelated_response = case / "other-upload.xml"
    origin_key = f"{workload.bucket}/{quote(key)}"
    request(
        "POST", f"{origin_key}?uploads", "--data-binary", "", output=unrelated_response
    )
    match = re.search(r"<UploadId>([^<>]+)</UploadId>", unrelated_response.read_text())
    if match is None:
        raise ValueError("could not establish a second upload owner for the abort test")
    unrelated = urlencode({"uploadId": match[1]})
    try:
        observer.fail_part = True
        check_failed_upload(workload, case)
        events = observer.take_reads()
        prove_owned_abort(events, match[1])
        request("GET", f"{origin_key}?{unrelated}")
        return events
    finally:
        request("DELETE", f"{origin_key}?{unrelated}")


def check_failed_upload(workload: Workload, case: Path) -> None:
    try:
        invoke(workload, case, "publish-large", case / "ready")
    except RuntimeError:
        if (case / "ready").exists() or (case / "pre_commit.json").exists():
            raise ValueError("a failed upload advanced the epoch") from None
    else:
        raise ValueError("the injected UploadPart error did not fail the epoch")


def failed_upload_id(events: list[dict]) -> str:
    failures = [
        event
        for event in events
        if event.get("part_number") == "2" and event["status"] == 503
    ]
    if len(failures) != 1 or not failures[0]["upload_id"]:
        raise ValueError("expected exactly one failed part with a known upload ID")
    return failures[0]["upload_id"]


def prove_owned_abort(events: list[dict], unrelated: str) -> None:
    aborts = [event for event in events if event["method"] == "DELETE"]
    owned = failed_upload_id(events)
    if len(aborts) != 1 or owned == unrelated or aborts[0]["upload_id"] != owned:
        raise ValueError("abort did not address the failed upload's owned ID")


def summarize(rounds: list[list[dict]]) -> dict:
    metrics = (
        "first_visible_seconds",
        "verified_drain_seconds",
        "worker_cpu_seconds",
        "worker_peak_rss_bytes",
        "put_request_bytes",
    )
    medians = {
        arm: {
            key: median(pair[arm][key] for block in rounds for pair in block)
            for key in metrics
        }
        for arm in ARMS
    }
    key = "verified_drain_seconds"
    return {
        "medians": medians,
        "paired_drain_intervals": [
            paired_round(
                [pair["direct"][key] for pair in block],
                [pair["multipart"][key] for pair in block],
            )
            for block in rounds
        ],
    }


def competing_epoch(
    workload: Workload,
    observer: ReviewProbe,
    payload: Path,
    *,
    identical: bool,
) -> dict:
    name = "race-identical" if identical else "race-conflict"
    case = prepare(workload, observer, name, "multipart")
    observer.race_bytes = payload
    observer.preset_abort = identical
    if identical:
        invoke(workload, case, "publish-large", case / "ready")
        verification = verify(workload, case)
        if verification["part"]["object"]["version_id"] != observer.winner["version"]:
            raise ValueError("manifest did not pin the independently created winner")
    else:
        reject_staging(workload, case)
        expect_missing(f"{workload.bucket}/{name}/epochs/{1:020}/manifest.json")
        verification = None
    events = observer.take_reads()
    prove_conflict(events)
    if identical:
        prove_absence_response(events)
    prove_winner(case, observer.winner)
    return {
        "winner": observer.winner.copy(),
        "requests": events,
        "manifest": verification,
    }


def prove_absence_response(events: list[dict]) -> None:
    missing = [
        event
        for event in events
        if event["method"] == "DELETE" and event["status"] == 404
    ]
    if len(missing) != 1 or not missing[0]["upload_id"]:
        raise ValueError("did not verify an already-settled owned abort")


def negative_preflights(
    workload: Workload, observer: ReviewProbe, completed: dict
) -> dict:
    original = race_payload(workload, completed["part"])
    changed = change_bytes(original)
    conflict = competing_epoch(workload, observer, changed, identical=False)
    identical = competing_epoch(workload, observer, original, identical=True)
    original.unlink()
    changed.unlink()
    dropped = cancelled_write(
        workload, observer, prepare(workload, observer, "dropped-write", "multipart")
    )
    return {
        "conflicting_completion": conflict,
        "identical_winner": identical,
        "dropped_write": dropped,
    }


def measure(workload: Workload, observer: ReviewProbe, report: dict) -> None:
    observer.max_put_bytes = 8 * 1024 * 1024
    completed = lost_completion(workload, observer)
    report["lost_completion"] = completed
    report["owned_abort"] = test_owned_abort(workload, observer, completed)
    report["negative_preflights"] = negative_preflights(workload, observer, completed)
    report["warmup"] = {
        arm: sample(workload, observer, arm, f"warmup-{arm}") for arm in ARMS
    }
    for number in range(ROUNDS):
        block = []
        report["rounds"].append(block)
        for index in range(PAIRS):
            pair = {}
            block.append(pair)
            order = ARMS[::-1] if (number + index) % 2 else ARMS
            for arm in order:
                pair[arm] = sample(
                    workload, observer, arm, f"run-{number}-{index}-{arm}"
                )
                save(workload.output / "results.json", report)
            if pair["direct"]["part"]["sha256"] != pair["multipart"]["part"]["sha256"]:
                raise ValueError(
                    "paired paths published different encoded Parquet bytes"
                )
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
            "part_bytes": PART_BYTES,
            "rounds": ROUNDS,
            "pairs_per_round": PAIRS,
            "budget_seconds": BUDGET,
            "invocation_seconds": INVOCATION,
        },
    }
    try:
        metadata = identity(binary, service)
        report["environment"] = metadata
        manifest = source_manifest(*SOURCES)
        path = output / "source-sha256.json"
        save(path, manifest)
        metadata["sha256"]["source_manifest"] = sha256_file(path)
        bucket = f"calc-flow-multi-{uuid4().hex[:16]}"
        request("PUT", bucket)
        request("PUT", f"{bucket}?versioning", "--data-binary", VERSIONING)
        workload = Workload(binary, cpu, output, bucket, started + BUDGET)
        with review_proxy(checked_endpoint()) as observer:
            measure(workload, observer, report)
        if (
            source_manifest(*SOURCES) != manifest
            or sha256_file(binary) != metadata["sha256"]["worker"]
        ):
            raise RuntimeError("source or worker changed during measurement")
        if time.monotonic() >= workload.deadline:
            raise TimeoutError("multipart profile exceeded its total budget")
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
