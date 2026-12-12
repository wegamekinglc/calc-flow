"""Compare finite file scans with Parquet publication and external verification."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import platform
import random
import signal
import statistics
import subprocess  # nosec B404
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import command_output, require_executable
from scripts.toolkit import sha256_file as sha256

ROW_GROUPS = 8
ROWS_PER_GROUP = 8192
IPC_ROWS_PER_BATCH = 2048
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


def source_manifest(package: Path | None = None) -> dict[str, str]:
    if package is not None:
        return {
            path.relative_to(package).as_posix(): sha256(path)
            for path in sorted(package.rglob("*.py"))
        }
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
            "crates/calc-flow-connectors/examples/batch_parquet_benchmark.rs",
        ],
        timeout=15,
    ).split("\0")
    paths = sorted({Path(name) for name in names if name})
    return {path.as_posix(): sha256(path) for path in paths if path.is_file()}


def fixture_batches() -> Iterator[pa.RecordBatch]:
    """Generate the same ordered wide data for Parquet and IPC."""
    random_bytes = random.Random(SEED)  # nosec B311
    alphabet = bytes(33 + (value % 94) for value in range(256))
    offsets = np.arange(0, PAYLOAD_BYTES * (ROWS_PER_GROUP + 1), PAYLOAD_BYTES, "int32")
    group_index = np.arange(ROWS_PER_GROUP, dtype="int64") % 4
    quantities = pa.array(group_index, mask=group_index == 2)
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
        yield pa.record_batch(
            [pa.array(ids), quantities, pa.array(ids / 4), text], schema=SCHEMA
        )


def fixture(path: Path) -> None:
    with pq.ParquetWriter(
        path, SCHEMA, compression="snappy", use_dictionary=False
    ) as writer:
        for batch in fixture_batches():
            writer.write_batch(batch)


def ipc_fixture(path: Path) -> None:
    options = pa.ipc.IpcWriteOptions(metadata_version=pa.ipc.MetadataVersion.V5)
    with (
        path.open("wb") as file,
        pa.ipc.new_file(file, SCHEMA, options=options) as writer,
    ):
        writer.write_batch(pa.RecordBatch.from_pylist([], schema=SCHEMA))
        for batch in fixture_batches():
            for offset in range(0, batch.num_rows, IPC_ROWS_PER_BATCH):
                writer.write_batch(batch.slice(offset, IPC_ROWS_PER_BATCH))


def ipc_expected(path: Path) -> list[tuple[int, float]]:
    with pa.memory_map(str(path)) as source:
        table = pa.ipc.open_file(source).read_all()
    if table.num_rows != ROWS or not table.schema.equals(SCHEMA):
        raise ValueError(
            "generated IPC fixture differs from its declared schema or row count"
        )
    return [
        (row, price)
        for row, quantity, price in zip(
            *(table.column(name).to_pylist() for name in ("id", "quantity", "price")),
            strict=True,
        )
        if START <= row < STOP and quantity is not None and quantity > 2
    ]


def csv_fixture(path: Path) -> None:
    """Generate ordered CSV containing commas, escaped quotes, and newlines."""
    payload = "x" * (PAYLOAD_BYTES - 4) + ',"\n,'
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(SCHEMA.names)
        for row in range(ROWS):
            quantity = row % 4
            writer.writerow((row, "" if quantity == 2 else quantity, row / 4, payload))


def csv_expected(path: Path) -> list[tuple[int, float]]:
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        if rows.fieldnames != SCHEMA.names:
            raise ValueError("generated CSV header differs from fixture schema")
        return [
            (int(row["id"]), float(row["price"]))
            for row in rows
            if START <= int(row["id"]) < STOP
            and row["quantity"]
            and int(row["quantity"]) > 2
        ]


def ndjson_fixture(path: Path) -> None:
    """Generate wide JSON records with escaped and multibyte string content."""
    payload = "x" * (PAYLOAD_BYTES - 6) + ',"\n文'
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in range(ROWS):
            quantity = row % 4
            record = {
                "id": row,
                "quantity": None if quantity == 2 else quantity,
                "price": row / 4,
                "payload": payload,
            }
            output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            output.write("\n")


def ndjson_expected(path: Path) -> list[tuple[int, float]]:
    with path.open(encoding="utf-8") as source:
        records = (json.loads(line) for line in source)
        return [
            (row["id"], row["price"])
            for row in records
            if START <= row["id"] < STOP
            and row["quantity"] is not None
            and row["quantity"] > 2
        ]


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


@dataclass(frozen=True, slots=True)
class Measurement:
    input_path: Path
    output: Path
    expected: list[tuple[int, float]]
    cpus: str
    deadline: float


def observe(process, destination, measurement, start):
    deadline = min(measurement.deadline, start + INVOCATION_SECONDS)
    visible = drain = None
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"publication timed out at {destination}")
        if visible is None and destination.is_file():
            visible = time.monotonic() - start
            readback(destination, measurement.expected)
            drain = time.monotonic() - start
        if worker_exited(process, destination) and drain is not None:
            return visible, drain
        time.sleep(POLL_SECONDS)


def worker_exited(process, destination: Path) -> bool:
    status = process.poll()
    if status is None:
        return False
    if status or not destination.is_file():
        raise RuntimeError(f"worker exited {status} at {destination}")
    # The publisher may exit between the file and exit polls.
    return True


def read_receipt(run: Path, file_bytes: int, expected_rows: int) -> dict:
    receipt = json.loads((run / "stdout.log").read_text())
    if receipt["rows"] != expected_rows or receipt["bytes"] != file_bytes:
        raise ValueError(f"published file differs from the native receipt at {run}")
    if receipt["read_chars"] <= 0:
        raise ValueError(f"Linux worker read counter missing at {run}")
    return receipt


def run_once(
    worker: list[str], run: Path, arm: str, measurement: Measurement
) -> dict[str, object]:
    input_path = measurement.input_path
    expected = measurement.expected
    cpus = measurement.cpus
    run.mkdir()
    destination = run / "published.parquet"
    usage_path = run / "usage.csv"
    command = [
        require_executable("taskset"),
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
        # The operator supplies a built local binary. The command never uses a shell.
        with subprocess.Popen(  # nosec B603  # nosemgrep
            command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            shell=False,
        ) as process:
            try:
                first_visible, full_drain = observe(
                    process, destination, measurement, start
                )
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, 0)
                    raise RuntimeError(f"{arm} left a live process group at {run}")
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    file_bytes = destination.stat().st_size
    receipt = read_receipt(run, file_bytes, len(expected))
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


def recovery_probe(binary: Path, measurement: Measurement) -> dict[str, object]:
    run = measurement.output / "recovery"
    input_path = measurement.input_path
    expected = measurement.expected
    cpus = measurement.cpus
    deadline = measurement.deadline
    run.mkdir()
    destination = run / "published.parquet"

    def attempt(arm: str) -> tuple[int, str]:
        command = [
            require_executable("taskset"),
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
        phase = subprocess.run(  # nosec B603  # nosemgrep
            command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            capture_output=True,
            text=True,
            timeout=remaining,
            check=False,
            shell=False,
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


def paired_verdict(intervals: list[dict]) -> str:
    threshold = 5 + 1e-12
    verdict = "no-confirmed-regression"
    if all(interval["low"] > threshold for interval in intervals):
        verdict = "regression"
    elif any(interval["high"] > threshold for interval in intervals):
        verdict = "inconclusive"
    elif all(interval["high"] < -threshold for interval in intervals):
        verdict = "improved"
    return verdict


def pairs_summary(rounds: list[list[dict[str, dict]]]) -> dict[str, object]:
    intervals = [
        paired_round(
            [pair["baseline"]["drain_seconds"] for pair in round_],
            [pair["candidate"]["drain_seconds"] for pair in round_],
        )
        for round_ in rounds
    ]
    timings = {
        arm: medians([pair[arm] for round_ in rounds for pair in round_])
        for arm in ("baseline", "candidate")
    }
    return {
        "verdict": paired_verdict(intervals),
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


def select_workers(binary: Path | None, python: Path | None):
    package = None
    python_identity = None
    if python is not None:
        worker = Path(__file__).with_name("python_worker.py").resolve()
        # Inspect the native module actually imported by the selected interpreter.
        native = Path(
            command_output(
                [
                    str(python),
                    "-c",
                    "from calc_flow import _native; print(_native.__file__)",
                ],
                timeout=15,
            )
        )
        python_identity = {
            "interpreter": str(python),
            "native_module": str(native),
            "version": command_output([str(python), "--version"], timeout=15),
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
    return native, package, python_identity, workers


def collect_python(measurement: Measurement, worker: list[str], report: dict) -> None:
    samples = []
    report["absolute_samples"] = samples
    for index in range(PYTHON_SAMPLES):
        destination = measurement.output / f"python-{index}"
        samples.append(run_once(worker, destination, "python", measurement))
        save(measurement.output / "results.json", report)
    report["summary"] = {"medians": medians(samples)}


def collect_native(
    measurement: Measurement, workers: dict, binary: Path, report: dict
) -> None:
    for round_number in range(ROUNDS):
        round_ = []
        report["rounds"].append(round_)
        for pair_number in range(PAIRS):
            pair = {}
            round_.append(pair)
            sequence = ("baseline", "candidate")
            if (round_number + pair_number) % 2:
                sequence = sequence[::-1]
            for arm in sequence:
                path = (
                    measurement.output
                    / f"round-{round_number}-pair-{pair_number}-{arm}"
                )
                pair[arm] = run_once(workers[arm], path, arm, measurement)
                save(measurement.output / "results.json", report)
    report["recovery_probe"] = recovery_probe(binary, measurement)
    report["summary"] = pairs_summary(report["rounds"])


def format_parameters(input_format: str) -> dict[str, object]:
    parameters: dict[str, object] = {
        "input_format": input_format,
        "row_groups": None,
        "rows_per_group": None,
        "ipc_rows_per_batch": None,
        "compression": None,
        "workload": f"{input_format} filter + projection + publication",
        "verification": "independent PyArrow schema and ordered row readback",
    }
    if input_format == "parquet":
        parameters.update(
            row_groups=ROW_GROUPS, rows_per_group=ROWS_PER_GROUP, compression="snappy"
        )
    elif input_format == "csv":
        parameters["verification"] = (
            "Python CSV oracle and independent PyArrow schema and row readback"
        )
    elif input_format == "ndjson":
        parameters["verification"] = (
            "Python JSON oracle and independent PyArrow schema and row readback"
        )
    elif input_format == "ipc":
        parameters.update(
            ipc_rows_per_batch=IPC_ROWS_PER_BATCH,
            verification="independent PyArrow IPC input and Parquet output readback",
        )
    return parameters


def new_report(measurement, native, python_identity, source_path, binary_hash):
    input_format = measurement.input_path.suffix[1:]
    return {
        "status": "incomplete",
        "parameters": {
            "seed": SEED,
            "input_rows": ROWS,
            **format_parameters(input_format),
            "payload_bytes_per_row": PAYLOAD_BYTES,
            "selection": {"lower_inclusive": START, "upper_exclusive": STOP},
            "expected_rows": len(expected_rows()),
            "rounds": ROUNDS if python_identity is None else None,
            "pairs_per_round": PAIRS if python_identity is None else None,
            "absolute_python_samples": PYTHON_SAMPLES
            if python_identity is not None
            else None,
            "budget_seconds": BUDGET_SECONDS,
            "per_invocation_seconds": INVOCATION_SECONDS,
            "poll_interval_seconds": POLL_SECONDS,
            "engine_cpus": measurement.cpus,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
            "cache": "preloaded (same fixture, warmup before measured pairs)",
            "control": (
                "same binary and writer, source pushdown disabled"
                if python_identity is None
                else "absolute Python public API, no version comparison"
            ),
        },
        "environment": {
            "host": platform.uname()._asdict(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "binary": str(native),
            "python_candidate": python_identity,
            "rustc": command_output(
                [require_executable("rustc"), "--version"], timeout=15
            ),
            "workspace_checkout": command_output(
                [require_executable("git"), "rev-parse", "HEAD"], timeout=15
            ),
            "dirty_paths": command_output(
                [require_executable("git"), "status", "--short"], timeout=15
            ).splitlines(),
            "sha256": {
                "binary": binary_hash,
                "lockfile": sha256(Path("Cargo.lock")),
                "harness": sha256(Path(__file__)),
                "source_manifest": sha256(source_path),
            },
        },
        "rounds": [],
    }


def verify_identity(measurement, package, native, source, report):
    hashes = report["environment"]["sha256"]
    if (
        time.monotonic() > measurement.deadline
        or source_manifest(package) != source
        or sha256(native) != hashes["binary"]
        or sha256(measurement.input_path) != hashes["fixture"]
    ):
        raise RuntimeError("measurement budget or recorded identity changed")


def prepare_fixture(measurement: Measurement) -> None:
    input_format = measurement.input_path.suffix[1:]
    generate, oracle = {
        "parquet": (fixture, None),
        "csv": (csv_fixture, csv_expected),
        "ndjson": (ndjson_fixture, ndjson_expected),
        "ipc": (ipc_fixture, ipc_expected),
    }[input_format]
    generate(measurement.input_path)
    if oracle is not None and oracle(measurement.input_path) != measurement.expected:
        raise ValueError(
            f"independent {input_format} oracle differs from fixture formula"
        )


def run(
    binary: Path | None,
    output: Path,
    cpus: str,
    python: Path | None,
    input_format: str = "parquet",
) -> None:
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    output.mkdir(parents=True)
    input_path = output / f"wide.{input_format}"
    measurement = Measurement(input_path, output, expected_rows(), cpus, deadline)
    native, package, python_identity, workers = select_workers(binary, python)
    binary_hash = sha256(native)
    source = source_manifest(package)
    source_path = output / "source-sha256.json"
    save(source_path, source)
    report = new_report(measurement, native, python_identity, source_path, binary_hash)
    try:
        prepare_fixture(measurement)
        report["environment"]["sha256"]["fixture"] = sha256(input_path)
        report["parameters"]["fixture_bytes"] = input_path.stat().st_size
        report["warmup"] = [
            run_once(workers[arm], output / f"warmup-{arm}", arm, measurement)
            for arm in workers
        ]
        if python is None:
            collect_native(measurement, workers, native, report)
        else:
            collect_python(measurement, workers["python"], report)
        verify_identity(measurement, package, native, source, report)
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
    parser.add_argument(
        "--input-format", choices=("parquet", "csv", "ndjson", "ipc"), default="parquet"
    )
    parser.add_argument("--cpus", default=str(min(os.sched_getaffinity(0))))
    args = parser.parse_args()
    run(
        args.binary.resolve(strict=True) if args.binary is not None else None,
        args.output.resolve(),
        args.cpus,
        args.python.absolute() if args.python is not None else None,
        args.input_format,
    )


if __name__ == "__main__":
    sys.exit(main())
