"""Measure version-pinned S3 Parquet row-group recovery with independent readback."""

from __future__ import annotations

import argparse
import os
import subprocess  # nosec B404
import time
from pathlib import Path

import pyarrow.parquet as pq

from benchmarks.connectors.batch_s3.fixture import (
    ROWS,
    ROWS_PER_GROUP,
    checked_endpoint,
    populate,
)
from benchmarks.connectors.batch_s3.probe import Probe, proxy
from benchmarks.connectors.batch_s3.run import (
    BUDGET,
    INVOCATION,
    PAIRS,
    ROUNDS,
    Workload,
    check_reads,
    identity,
    median,
    observe,
    project,
    run_once,
    samples,
    save,
    source_manifest,
)
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import require_executable, sha256_file

ARMS = ("linear", "seek")
BATCH_ROWS = 1024
CUT_ROWS = 7 * ROWS_PER_GROUP + BATCH_ROWS
SOURCES = ("benchmarks/connectors/stream_s3/run.py",)


def checkpoint(
    binding: dict[str, str],
    observer: Probe,
    binary: Path,
    output: Path,
    deadline: float,
) -> None:
    definition = project(binding, observer.endpoint)
    definition["runtime"] = {"mode": "stream", "options": {}}
    definition["sources"][0]["options"]["max_batch_rows"] = BATCH_ROWS
    definition["sources"][0]["watermark"] = {"policy": "disabled"}
    project_path = output / "project.json"
    cursor_path = output / "checkpoint.json"
    save(project_path, definition)
    argv = [str(binary), "prepare", str(project_path), str(cursor_path)]
    with subprocess.Popen(  # nosec B603  # nosemgrep
        argv,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
        start_new_session=True,
    ) as process:
        started = time.monotonic()
        observe(process, cursor_path, started, min(deadline, started + INVOCATION))
    check_reads(observer.take_reads(), binding["version_id"])


def summarize(rounds: list[list[dict]]) -> dict:
    metric = "verified_drain_seconds"
    return {
        "medians": {arm: median(rounds, arm) for arm in ARMS},
        "paired_drain_intervals": [
            paired_round(
                [pair["linear"][metric] for pair in round_],
                [pair["seek"][metric] for pair in round_],
            )
            for round_ in rounds
        ],
    }


def provenance(output: Path, metadata: dict) -> None:
    metadata["sha256"].update(
        {
            "project": sha256_file(output / "project.json"),
            "checkpoint": sha256_file(output / "checkpoint.json"),
            "original": sha256_file(output / "original.parquet"),
        }
    )


def measure(
    binary: Path, cpu: str, output: Path, report: dict, deadline: float
) -> None:
    with proxy(checked_endpoint()) as observer:

        def prepare(binding: dict[str, str]) -> None:
            checkpoint(binding, observer, binary, output, deadline)

        report["fixture"] = populate(output, wide=True, after_original=prepare)
        expected = pq.ParquetFile(output / "original.parquet").read().slice(CUT_ROWS)
        workload = Workload(
            binary,
            output,
            cpu,
            deadline,
            expected,
            report["fixture"]["version_id"],
            ".ready",
        )
        report["warmup"] = {
            arm: run_once(workload, observer, arm, f"warmup-{arm}") for arm in ARMS
        }
        samples(workload, observer, report, ARMS)
    report["summary"] = summarize(report["rounds"])


def run(binary: Path, cpu: str, output: Path, service: Path) -> None:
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
            "batch_rows": BATCH_ROWS,
            "cut_rows": CUT_ROWS,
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
        manifest_path = output / "source-sha256.json"
        save(manifest_path, manifest)
        metadata["sha256"]["source_manifest"] = sha256_file(manifest_path)
        measure(binary, cpu, output, report, started + BUDGET)
        provenance(output, metadata)
        if (
            source_manifest(*SOURCES) != manifest
            or sha256_file(binary) != metadata["sha256"]["worker"]
        ):
            raise RuntimeError("benchmark source or worker changed")
        if time.monotonic() >= started + BUDGET:
            raise TimeoutError("the profile exceeded its total budget")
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
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--service", type=Path, required=True)
    args = parser.parse_args()
    require_executable("taskset")
    run(args.binary.resolve(), args.cpu, args.output.resolve(), args.service.resolve())


if __name__ == "__main__":
    main()
