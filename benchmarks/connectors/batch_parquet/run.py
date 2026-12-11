"""Compare native finite Parquet writes with and without scan pushdown."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import random
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.benchmark_suite.statistics import paired_round

ROW_GROUPS = 8
ROWS_PER_GROUP = 8192
PAYLOAD_BYTES = 896
GROUP = 4
ROWS = ROW_GROUPS * ROWS_PER_GROUP
START = GROUP * ROWS_PER_GROUP
STOP = START + ROWS_PER_GROUP
SEED = 837
ROUNDS = 2
PAIRS = 10
PYTHON_SAMPLES = 10
BUDGET_SECONDS = 600
INVOCATION_SECONDS = 12
POLL_SECONDS = 0.002
SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64(), nullable=False),
        pa.field("quantity", pa.int64()),
        pa.field("price", pa.float64(), nullable=False),
        pa.field("payload", pa.string(), nullable=False),
    ]
)
RESULT_SCHEMA = pa.schema([SCHEMA.field("id"), SCHEMA.field("price")])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(package: Path | None = None) -> dict[str, str]:
    if package is not None:
        return {
            path.relative_to(package).as_posix(): sha256(path)
            for path in sorted(package.rglob("*.py"))
        }
    names = subprocess.check_output(
        [
            "git",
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
            "crates/calc-flow-connectors/examples/batch_parquet_benchmark.rs",
        ]
    ).split(b"\0")
    paths = sorted({Path(os.fsdecode(name)) for name in names if name})
    return {path.as_posix(): sha256(path) for path in paths if path.is_file()}


def fixture(path: Path) -> None:
    """Write the same narrow selection into an independently generated wide file."""
    random_bytes = random.Random(SEED)
    alphabet = bytes(33 + (value % 94) for value in range(256))
    offsets = np.arange(0, PAYLOAD_BYTES * (ROWS_PER_GROUP + 1), PAYLOAD_BYTES, "int32")
    group_index = np.arange(ROWS_PER_GROUP, dtype="int64") % 4
    quantities = pa.array(group_index, mask=group_index == 2)
    with pq.ParquetWriter(
        path, SCHEMA, compression="snappy", use_dictionary=False
    ) as writer:
        for offset in range(0, ROWS, ROWS_PER_GROUP):
            ids = np.arange(offset, offset + ROWS_PER_GROUP, dtype="int64")
            payload = random_bytes.randbytes(ROWS_PER_GROUP * PAYLOAD_BYTES).translate(
                alphabet
            )
            text = pa.Array.from_buffers(
                pa.string(),
                ROWS_PER_GROUP,
                [None, pa.py_buffer(offsets), pa.py_buffer(payload)],
            )
            writer.write_batch(
                pa.record_batch(
                    [pa.array(ids), quantities, pa.array(ids / 4), text], schema=SCHEMA
                )
            )


def expected_rows() -> list[tuple[int, float]]:
    return [(row, row / 4) for row in range(START, STOP) if row % 4 == 3]


def readback(path: Path, expected: list[tuple[int, float]]) -> None:
    table = pq.ParquetFile(path).read()
    if not table.schema.equals(RESULT_SCHEMA, check_metadata=False):
        raise ValueError(f"published schema differs from the oracle: {table.schema}")
    ids, prices = (table.column(name).to_pylist() for name in ("id", "price"))
    if list(zip(ids, prices, strict=True)) != expected:
        raise ValueError("published rows differ from the ordered oracle")


def worker_usage(path: Path) -> dict[str, float | int]:
    fields = path.read_text().strip().split(",")
    if len(fields) != 3:
        raise ValueError(f"invalid GNU time output: {fields}")
    user, system, rss = fields
    return {
        "engine_cpu_seconds": float(user) + float(system),
        "engine_peak_rss_bytes": int(rss) * 1024,
    }


def run_once(
    worker: list[str],
    input_path: Path,
    run: Path,
    arm: str,
    expected: list[tuple[int, float]],
    cpus: str,
    deadline: float,
) -> dict[str, object]:
    run.mkdir()
    destination = run / "published.parquet"
    usage_path = run / "usage.csv"
    command = [
        "taskset",
        "-c",
        cpus,
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage_path),
        *worker,
        str(input_path),
        str(destination),
        str(START),
        str(STOP),
    ]
    with (
        (run / "stdout.log").open("w") as stdout,
        (run / "stderr.log").open("w") as stderr,
    ):
        start = time.monotonic()
        invocation_end = min(deadline, start + INVOCATION_SECONDS)
        first_visible = None
        full_drain = None
        # The operator supplies a built local binary. Only these args are executed.
        # nosemgrep: dangerous-subprocess-use-audit
        with subprocess.Popen(  # nosec B603
            command,
            cwd=run,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        ) as process:
            try:
                while True:
                    if time.monotonic() >= invocation_end:
                        raise TimeoutError(f"{arm} timed out at {run}")
                    if first_visible is None and destination.is_file():
                        first_visible = time.monotonic() - start
                        readback(destination, expected)
                        full_drain = time.monotonic() - start
                    status = process.poll()
                    if status is not None:
                        if status or first_visible is None:
                            # The publisher may exit between the file and exit polls.
                            if status or not destination.is_file():
                                raise RuntimeError(f"{arm} exited {status} at {run}")
                            continue
                        break
                    time.sleep(POLL_SECONDS)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, 0)
                    raise RuntimeError(f"{arm} left a live process group at {run}")
            finally:
                # Also covers failure in the external oracle and reader.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    if full_drain is None:
        raise ValueError(f"no verified output from {arm} at {run}")
    receipt = json.loads((run / "stdout.log").read_text())
    file_bytes = destination.stat().st_size
    if receipt["rows"] != len(expected) or receipt["bytes"] != file_bytes:
        raise ValueError(
            f"published file differs from the native write receipt at {run}"
        )
    if receipt["read_chars"] <= 0:
        raise ValueError(f"Linux worker read counter missing at {run}")
    return {
        "arm": arm,
        "launch_monotonic_seconds": start,
        "first_visible_seconds": first_visible,
        "drain_seconds": full_drain,
        "rows_per_second": len(expected) / full_drain,
        "verified_ordered_rows": len(expected),
        "published_bytes": file_bytes,
        "published_sha256": sha256(destination),
        "receipt": receipt,
        **worker_usage(usage_path),
    }


def recovery_probe(
    binary: Path,
    input_path: Path,
    run: Path,
    expected: list[tuple[int, float]],
    cpus: str,
    deadline: float,
) -> dict[str, object]:
    run.mkdir()
    destination = run / "published.parquet"

    def attempt(arm: str) -> tuple[int, str]:
        command = [
            "taskset",
            "-c",
            cpus,
            str(binary),
            arm,
            str(input_path),
            str(destination),
            str(START),
            str(STOP),
        ]
        remaining = min(INVOCATION_SECONDS, deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("recovery probe exhausted the measurement budget")
        # The operator supplies the same executable as the benchmark.
        # nosemgrep: dangerous-subprocess-use-audit
        phase = subprocess.run(  # nosec B603
            command,
            cwd=run,
            capture_output=True,
            text=True,
            timeout=remaining,
            check=False,
        )
        (run / f"{arm}-stdout.log").write_text(phase.stdout)
        (run / f"{arm}-stderr.log").write_text(phase.stderr)
        return phase.returncode, phase.stdout

    exit_code, stdout = attempt("exit-after-publication")
    if exit_code != 73 or stdout.strip():
        raise ValueError(
            "fault worker did not exit after publication and before receipt"
        )
    readback(destination, expected)
    file_hash = sha256(destination)
    unavailable = input_path.with_suffix(".temporarily-unavailable")
    input_path.rename(unavailable)
    try:
        verify_code, stdout = attempt("verify")
    finally:
        unavailable.rename(input_path)
    if verify_code:
        raise ValueError("replacement process could not verify the publication")
    receipt = json.loads(stdout)
    if (
        receipt["rows"] != len(expected)
        or receipt["bytes"] != destination.stat().st_size
    ):
        raise ValueError("verified receipt does not describe the published file")
    if sha256(destination) != file_hash:
        raise ValueError("verification changed the published file")
    return {
        "fault_exit_code": exit_code,
        "verified_in_fresh_process": True,
        "source_unavailable_during_verification": True,
        "published_sha256": file_hash,
        "receipt": receipt,
    }


def medians(observations: list[dict]) -> dict[str, float]:
    result = {
        name: statistics.median(value[name] for value in observations)
        for name in (
            "first_visible_seconds",
            "drain_seconds",
            "rows_per_second",
            "engine_cpu_seconds",
            "engine_peak_rss_bytes",
        )
    }
    for name in ("read_chars", "compile_seconds", "write_seconds", "api_seconds"):
        if all(name in value["receipt"] for value in observations):
            result[f"worker_{name}"] = statistics.median(
                value["receipt"][name] for value in observations
            )
    return result


def pairs_summary(rounds: list[list[dict[str, dict]]]) -> dict[str, object]:
    intervals = [
        paired_round(
            [pair["baseline"]["drain_seconds"] for pair in round_],
            [pair["candidate"]["drain_seconds"] for pair in round_],
        )
        for round_ in rounds
    ]
    threshold = 5 + 1e-12
    verdict = "no-confirmed-regression"
    if all(interval["low"] > threshold for interval in intervals):
        verdict = "regression"
    elif any(interval["high"] > threshold for interval in intervals):
        verdict = "inconclusive"
    elif all(interval["high"] < -threshold for interval in intervals):
        verdict = "improved"
    timings = {
        arm: medians([pair[arm] for round_ in rounds for pair in round_])
        for arm in ("baseline", "candidate")
    }
    return {
        "verdict": verdict,
        "paired_round_intervals": intervals,
        "medians": timings,
        "worker_requested_bytes_reduced": (
            timings["candidate"]["worker_read_chars"]
            < timings["baseline"]["worker_read_chars"]
        ),
    }


def save(path: Path, report: dict[str, object]) -> None:
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run(binary: Path | None, output: Path, cpus: str, python: Path | None) -> None:
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    output.mkdir(parents=True)
    input_path = output / "wide.parquet"
    rounds = []
    package = None
    python_identity = None
    if python is not None:
        worker = Path(__file__).with_name("python_worker.py").resolve()
        # Inspect the native module actually imported by the selected interpreter.
        # nosemgrep: dangerous-subprocess-use-audit
        native = Path(
            subprocess.check_output(  # nosec B603
                [
                    str(python),
                    "-c",
                    "from calc_flow import _native; print(_native.__file__)",
                ],
                text=True,
            ).strip()
        )
        python_identity = {
            "interpreter": str(python),
            "native_module": str(native),
            "version": subprocess.check_output(
                [str(python), "--version"], text=True
            ).strip(),
            "sha256": {
                "interpreter": sha256(python),
                "worker": sha256(worker),
                "native_module": sha256(native),
            },
        }
        package = native.parent
        workers = {"python": [str(python), str(worker)]}
    else:
        if binary is None:
            raise ValueError("native benchmark requires the Rust example binary")
        native = binary
        workers = {
            "baseline": [str(binary), "baseline"],
            "candidate": [str(binary), "candidate"],
        }
    binary_hash = sha256(native)
    source = source_manifest(package)
    source_path = output / "source-sha256.json"
    save(source_path, source)
    report = {
        "status": "incomplete",
        "parameters": {
            "seed": SEED,
            "input_rows": ROWS,
            "row_groups": ROW_GROUPS,
            "rows_per_group": ROWS_PER_GROUP,
            "payload_bytes_per_row": PAYLOAD_BYTES,
            "selection": {"lower_inclusive": START, "upper_exclusive": STOP},
            "expected_rows": len(expected_rows()),
            "rounds": ROUNDS if python is None else None,
            "pairs_per_round": PAIRS if python is None else None,
            "absolute_python_samples": PYTHON_SAMPLES if python is not None else None,
            "budget_seconds": BUDGET_SECONDS,
            "per_invocation_seconds": INVOCATION_SECONDS,
            "poll_interval_seconds": POLL_SECONDS,
            "engine_cpus": cpus,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
            "compression": "snappy",
            "cache": "preloaded (same fixture, warmup before measured pairs)",
            "workload": "native Parquet filter + projection + atomic write",
            "control": (
                "same binary and writer, source pushdown disabled"
                if python is None
                else "absolute Python public API, no version comparison"
            ),
            "verification": "independent PyArrow schema and ordered row readback",
        },
        "environment": {
            "host": platform.uname()._asdict(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "binary": str(native),
            "python_candidate": python_identity,
            "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
            "workspace_checkout": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "dirty_paths": subprocess.check_output(
                ["git", "status", "--short"], text=True
            ).splitlines(),
            "sha256": {
                "binary": binary_hash,
                "lockfile": sha256(Path("Cargo.lock")),
                "harness": sha256(Path(__file__)),
                "source_manifest": sha256(source_path),
            },
        },
        "rounds": rounds,
    }
    try:
        fixture(input_path)
        report["environment"]["sha256"]["fixture"] = sha256(input_path)
        report["parameters"]["fixture_bytes"] = input_path.stat().st_size
        expected = expected_rows()
        report["warmup"] = [
            run_once(
                workers[arm],
                input_path,
                output / f"warmup-{arm}",
                arm,
                expected,
                cpus,
                deadline,
            )
            for arm in workers
        ]
        if python is not None:
            samples = []
            report["absolute_samples"] = samples
            for index in range(PYTHON_SAMPLES):
                sample = run_once(
                    workers["python"],
                    input_path,
                    output / f"python-{index}",
                    "python",
                    expected,
                    cpus,
                    deadline,
                )
                samples.append(sample)
                save(output / "results.json", report)
            report["summary"] = {"medians": medians(samples)}
        else:
            for round_number in range(ROUNDS):
                round_ = []
                rounds.append(round_)
                for pair_number in range(PAIRS):
                    pair = {}
                    round_.append(pair)
                    sequence = ("baseline", "candidate")
                    if (round_number + pair_number) % 2:
                        sequence = sequence[::-1]
                    for arm in sequence:
                        dest = output / f"round-{round_number}-pair-{pair_number}-{arm}"
                        pair[arm] = run_once(
                            workers[arm],
                            input_path,
                            dest,
                            arm,
                            expected,
                            cpus,
                            deadline,
                        )
                        save(output / "results.json", report)
            report["recovery_probe"] = recovery_probe(
                native, input_path, output / "recovery", expected, cpus, deadline
            )
            report["summary"] = pairs_summary(rounds)
        if (
            time.monotonic() > deadline
            or source_manifest(package) != source
            or sha256(native) != binary_hash
            or sha256(input_path) != report["environment"]["sha256"]["fixture"]
        ):
            raise RuntimeError("measurement budget or recorded identity changed")
        report["status"] = "complete"
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        report["error"] = str(error)
        raise
    finally:
        report["elapsed_wall_seconds"] = time.monotonic() - started
        save(output / "results.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    worker = parser.add_mutually_exclusive_group(required=True)
    worker.add_argument("--binary", type=Path)
    worker.add_argument(
        "--python", type=Path, help="measure the installed Python public API"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpus", default=str(min(os.sched_getaffinity(0))))
    args = parser.parse_args()
    run(
        args.binary.resolve(strict=True) if args.binary is not None else None,
        args.output.resolve(),
        args.cpus,
        args.python.absolute() if args.python is not None else None,
    )


if __name__ == "__main__":
    sys.exit(main())
