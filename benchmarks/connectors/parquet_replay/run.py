"""Measure Parquet checkpoint seek against sequential replay, with external readback."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import random
import signal
import statistics
import subprocess  # nosec B404
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import command_output, require_executable, sha256_file

ROWS = 65_536
GROUP_ROWS = 8_192
BATCH_ROWS = 1_024
CUT = 7 * GROUP_ROWS + BATCH_ROWS
PAYLOAD_BYTES = 512
SEED = 837
ROUNDS = 2
PAIRS = 10
BUDGET = 600
INVOCATION = 15
POLL = 0.002
SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64(), nullable=False),
        pa.field("payload", pa.binary(PAYLOAD_BYTES), nullable=False),
    ]
)


@dataclass(frozen=True)
class Measurement:
    binary: Path
    output: Path
    cpu: str
    deadline: float
    expected: pa.Table

    def command(self, arm: str, target: Path, first: Path) -> list[str]:
        return [
            require_executable("taskset"),
            "-c",
            self.cpu,
            str(self.binary),
            arm,
            str(self.output / "input.parquet"),
            str(self.output / "cut.json"),
            str(target),
            str(first),
        ]


def write_fixture(path: Path) -> None:
    # A fixed generator makes the fixture comparable across the matched arms.
    generator = random.Random(SEED)  # nosec B311
    with pq.ParquetWriter(path, SCHEMA, compression="snappy") as writer:
        for start in range(0, ROWS, GROUP_ROWS):
            payload = generator.randbytes(GROUP_ROWS * PAYLOAD_BYTES)
            columns = [
                pa.array(range(start, start + GROUP_ROWS), type=pa.int64()),
                pa.Array.from_buffers(
                    SCHEMA.field("payload").type,
                    GROUP_ROWS,
                    [None, pa.py_buffer(payload)],
                ),
            ]
            writer.write_batch(pa.record_batch(columns, schema=SCHEMA))


def source_hashes() -> dict[str, str]:
    names = command_output(
        [
            require_executable("git"),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "crates/calc-flow/Cargo.toml",
            "crates/calc-flow/src",
            "crates/calc-flow-connectors/Cargo.toml",
            "crates/calc-flow-connectors/src",
            "crates/calc-flow-connectors/examples/stream_parquet_replay_benchmark.rs",
        ],
        timeout=15,
    ).split("\0")
    return {name: sha256_file(Path(name)) for name in sorted(set(names)) if name}


def save(path: Path, report: object) -> None:
    path.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def prepare(binary: Path, output: Path, cpu: str, deadline: float) -> Measurement:
    path = output / "input.parquet"
    write_fixture(path)
    fixture = pq.ParquetFile(path)
    sizes = [
        fixture.metadata.row_group(i).num_rows for i in range(fixture.num_row_groups)
    ]
    if sizes != [GROUP_ROWS] * (ROWS // GROUP_ROWS):
        raise ValueError("PyArrow fixture group layout differs from the workload")
    expected = fixture.read().slice(CUT)
    measurement = Measurement(binary, output, cpu, deadline, expected)
    command_output(
        measurement.command("prepare", output / "unused", output / "unused-first"),
        timeout=min(INVOCATION, deadline - time.monotonic()),
    )
    payload = json.loads((output / "cut.json").read_bytes())["payload"]
    if (payload["row"], payload["row_group"], payload["row_in_group"]) != (
        CUT,
        CUT // GROUP_ROWS,
        CUT % GROUP_ROWS,
    ):
        raise ValueError("checkpoint cursor did not cut inside the intended row group")
    return measurement


def finish_process(
    process: subprocess.Popen, first: Path, started: float, deadline: float
):
    visible = None
    try:
        while time.monotonic() < deadline:
            if visible is None and first.is_file():
                visible = time.monotonic() - started
            status = process.poll()
            if status is not None:
                return observed_marker(status, visible, first, started)
            time.sleep(POLL)
        raise TimeoutError("replay worker exceeded its invocation budget")
    finally:
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=INVOCATION)


def observed_marker(
    status: int, visible: float | None, first: Path, started: float
) -> float:
    if status != 0:
        raise RuntimeError(f"worker exited with code {status}")
    if visible is not None:
        return visible
    if first.is_file():
        return time.monotonic() - started
    raise RuntimeError("worker finished without the first-batch marker")


def run_once(measurement: Measurement, arm: str, label: str) -> dict:
    case = measurement.output / label
    case.mkdir()
    output = case / "suffix.parquet"
    first = case / "first"
    usage = case / "usage.csv"
    stdout_file = case / "stdout.json"
    argv = [
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage),
        *measurement.command(arm, output, first),
    ]
    started = time.monotonic()
    deadline = min(measurement.deadline, started + INVOCATION)
    with (
        stdout_file.open("w", encoding="utf-8") as stdout,
        (case / "stderr.log").open("w", encoding="utf-8") as stderr,
        subprocess.Popen(  # nosec B603  # nosemgrep
            argv,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        ) as worker,
    ):
        visible = finish_process(worker, first, started, deadline)
    actual = pq.ParquetFile(output).read()
    if not actual.equals(measurement.expected, check_metadata=True):
        raise ValueError(f"{label}: suffix schema or ordered row content differs")
    drain = time.monotonic() - started
    if time.monotonic() >= deadline:
        raise TimeoutError(f"{label}: external readback exceeded the invocation budget")
    details = json.loads(stdout_file.read_bytes())
    if first.read_text(encoding="utf-8") != str(BATCH_ROWS) or details["batches"] != (
        (ROWS - CUT) // BATCH_ROWS
    ):
        raise ValueError(f"{label}: emitted batch limits do not match the workload")
    user, system, rss = usage.read_text(encoding="utf-8").strip().split(",")
    output_hash = sha256_file(output)
    output.unlink()
    return {
        "first_batch_seconds": visible,
        "verified_drain_seconds": drain,
        "worker_cpu_seconds": float(user) + float(system),
        "worker_peak_rss_bytes": int(rss) * 1024,
        "worker_read_chars": details["read_chars"],
        "verified_rows": actual.num_rows,
        "output_sha256": output_hash,
    }


def sample(measurement: Measurement, report: dict) -> None:
    for index in range(ROUNDS):
        round_ = []
        report["rounds"].append(round_)
        for pair_number in range(PAIRS):
            pair = {}
            round_.append(pair)
            arms = (
                ("seek", "linear") if (index + pair_number) % 2 else ("linear", "seek")
            )
            for arm in arms:
                pair[arm] = run_once(
                    measurement, arm, f"round-{index}-{pair_number}-{arm}"
                )
                save(measurement.output / "results.json", report)


def summarize(rounds: list[list[dict]]) -> dict:
    metric = "verified_drain_seconds"
    intervals = [
        paired_round(
            [pair["linear"][metric] for pair in round_],
            [pair["seek"][metric] for pair in round_],
        )
        for round_ in rounds
    ]
    return {
        "verdict": verdict(intervals),
        "paired_drain_round_intervals": intervals,
        "medians": {arm: medians(rounds, arm) for arm in ("linear", "seek")},
    }


def verdict(intervals: list[dict]) -> str:
    if all(interval["high"] < 0 for interval in intervals):
        return "seek faster"
    if all(interval["low"] > 0 for interval in intervals):
        return "seek slower"
    return "inconclusive"


def medians(rounds: list[list[dict]], arm: str) -> dict:
    samples = [pair[arm] for round_ in rounds for pair in round_]
    fields = (
        "first_batch_seconds",
        "verified_drain_seconds",
        "worker_cpu_seconds",
        "worker_peak_rss_bytes",
        "worker_read_chars",
    )
    return {key: statistics.median(item[key] for item in samples) for key in fields}


def parameters(cpu: str) -> dict:
    return {
        "input_rows": ROWS,
        "rows_per_group": GROUP_ROWS,
        "batch_rows": BATCH_ROWS,
        "cut_after_rows": CUT,
        "suffix_rows": ROWS - CUT,
        "payload_bytes_per_row": PAYLOAD_BYTES,
        "fixture_seed": SEED,
        "rounds": ROUNDS,
        "adjacent_pairs_per_round": PAIRS,
        "engine_cpu": cpu,
        "observer_cpus": sorted(os.sched_getaffinity(0)),
        "total_budget_seconds": BUDGET,
        "invocation_budget_seconds": INVOCATION,
        "poll_seconds": POLL,
        "baseline": "same source scans and discards through the saved cursor",
        "candidate": "same source opens at the saved cursor",
        "verification": "external PyArrow ordered suffix and schema plus batch bounds",
    }


def environment(binary: Path) -> dict:
    return {
        "git": command_output(
            [require_executable("git"), "rev-parse", "HEAD"], timeout=15
        ),
        "host": platform.uname()._asdict(),
        "rustc": command_output([require_executable("rustc"), "--version"], timeout=15),
        "python": platform.python_version(),
        "pyarrow": pa.__version__,
        "binary": str(binary),
        "sha256": {
            "binary": sha256_file(binary),
            "harness": sha256_file(Path(__file__)),
            "lockfile": sha256_file(Path("Cargo.lock")),
        },
    }


def verify_identity(measurement: Measurement, manifest: dict, report: dict) -> None:
    expected = report["environment"]["sha256"]
    paths = {
        "fixture": measurement.output / "input.parquet",
        "cursor": measurement.output / "cut.json",
        "binary": measurement.binary,
        "harness": Path(__file__),
        "lockfile": Path("Cargo.lock"),
        "source_manifest": measurement.output / "source-sha256.json",
    }
    if any(sha256_file(path) != expected[key] for key, path in paths.items()):
        raise RuntimeError("the worker, source record, or input fixture changed")
    if source_hashes() != manifest or time.monotonic() >= measurement.deadline:
        raise RuntimeError("the source tree changed or the measurement budget expired")


def run(binary: Path, output: Path, cpu: str) -> None:
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "incomplete",
        "environment": environment(binary),
        "parameters": parameters(cpu),
        "rounds": [],
    }
    try:
        manifest = source_hashes()
        source_path = output / "source-sha256.json"
        save(source_path, manifest)
        measurement = prepare(binary, output, cpu, started + BUDGET)
        report["environment"]["sha256"].update(
            fixture=sha256_file(output / "input.parquet"),
            cursor=sha256_file(output / "cut.json"),
            source_manifest=sha256_file(source_path),
        )
        report["warmup"] = {
            arm: run_once(measurement, arm, f"warmup-{arm}")
            for arm in ("linear", "seek")
        }
        sample(measurement, report)
        verify_identity(measurement, manifest, report)
        report["summary"] = summarize(report["rounds"])
        report["status"] = "complete"
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        report["error"] = str(error)
        raise
    finally:
        report["elapsed_wall_seconds"] = time.monotonic() - started
        save(output / "results.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", required=True)
    args = parser.parse_args()
    run(args.binary.resolve(strict=True), args.output.resolve(), args.cpu)


if __name__ == "__main__":
    main()
