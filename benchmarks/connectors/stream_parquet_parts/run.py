"""Compare one Parquet file per message against grouped writes in a managed epoch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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

ROWS = 2048
BUDGET_SECONDS = 600
SCHEMA = pa.schema([("id", pa.int64()), ("total", pa.float64())])


def write_input(path):
    with path.open("w", encoding="ascii") as handle:
        for row in range(ROWS):
            handle.write(json.dumps({"id": row, "quantity": 2, "price": float(row)}))
            handle.write("\n")


def verify_output(root, *, expected_parts):
    epochs = sorted((root / "results").glob("epoch=*"))
    if len(epochs) != 1:
        raise ValueError(f"expected one published epoch, found {epochs}")
    epoch = epochs[0]
    manifest = json.loads((epoch / "manifest.json").read_text(encoding="utf-8"))
    names = manifest["parts"]
    if len(names) != expected_parts or manifest["rows"] != ROWS:
        raise ValueError(
            f"unexpected part count {len(names)} or rows {manifest['rows']}"
        )
    files = sorted(epoch.glob("*.parquet"))
    if [path.name for path in files] != names:
        raise ValueError("Parquet inventory differs from the published manifest")
    verify_rows(files)


def verify_rows(files):
    index = 0
    for path in files:
        table = pq.ParquetFile(path).read(use_threads=False)
        if not table.schema.equals(SCHEMA, check_metadata=False):
            raise ValueError("unexpected schema")
        for row in table.to_pylist():
            if row != {"id": index, "total": 2.0 * index}:
                raise ValueError(f"row {index} differs from the oracle")
            index += 1
    if index != ROWS:
        raise ValueError(f"expected {ROWS} rows, found {index}")


@dataclass(frozen=True, slots=True)
class Measurement:
    binary: Path
    fixture: Path
    engine_cpu: int
    deadline: float


def run_worker(measurement, root, arm):
    root.mkdir()
    stdout = root / "stdout.log"
    usage = root / "usage.csv"
    command = [
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage),
        require_executable("taskset"),
        "-c",
        str(measurement.engine_cpu),
        str(measurement.binary),
        arm,
        str(measurement.fixture),
        str(root),
    ]
    visible, drain, started = observe(command, root, arm, measurement.deadline)
    receipt = read_receipt(stdout, arm)
    expected_parts = part_count(arm)
    physical = committed_bytes(root)
    user, system, peak_kib = map(float, usage.read_text().split(","))
    if time.monotonic() >= measurement.deadline:
        raise TimeoutError("worker exceeded the shared deadline")
    return {
        "visible_seconds": visible - started,
        "worker_seconds": receipt["seconds"],
        "verified_drain_seconds": drain - started,
        "cpu_seconds": user + system,
        "max_rss_kib": peak_kib,
        "committed_bytes": physical,
        "committed_parts": expected_parts,
        "verified_rows": ROWS,
    }


def observe(command, root, arm, deadline):
    started = time.monotonic()
    with (
        (root / "stdout.log").open("w") as out,
        (root / "stderr.log").open("w") as err,
        subprocess.Popen(  # nosec B603  # nosemgrep
            command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            stdout=out,
            stderr=err,
            start_new_session=True,
            shell=False,
        ) as process,
    ):
        try:
            visible, drain = wait_for_publication(process, root, arm, deadline)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    return visible, drain, started


def wait_for_publication(process, root, arm, deadline):
    destination = root / "results" / "epoch=1"
    visible = drain = None
    while time.monotonic() < deadline:
        if visible is None and destination.is_dir():
            visible = time.monotonic()
            verify_output(root, expected_parts=part_count(arm))
            drain = time.monotonic()
        status = process.poll()
        if status:
            raise RuntimeError(f"{arm} worker exited {status}: {root / 'stderr.log'}")
        if status is not None and drain is not None:
            return visible, drain
        time.sleep(0.002)
    raise TimeoutError(f"worker exceeded shared deadline: {root}")


def read_receipt(stdout, arm):
    receipt = json.loads(stdout.read_text())
    if receipt["rows"] != ROWS or receipt["delivery"] != "exactly_once":
        raise ValueError(f"{arm} produced an invalid native receipt: {receipt}")
    return receipt


def part_count(arm):
    return ROWS if arm == "baseline" else ROWS // 256


def committed_bytes(root):
    return sum(
        path.stat().st_size for path in (root / "results").glob("epoch=*/*.parquet")
    )


def median_metrics(rows):
    return {key: statistics.median(row[key] for row in rows) for key in rows[0]}


def summarize(rounds):
    medians = {}
    for arm in ("baseline", "candidate"):
        rows = [pair[arm] for round_ in rounds for pair in round_]
        medians[arm] = median_metrics(rows)
    intervals = [
        paired_round(
            [pair["baseline"]["verified_drain_seconds"] for pair in round_],
            [pair["candidate"]["verified_drain_seconds"] for pair in round_],
        )
        for round_ in rounds
    ]
    return {"medians": medians, "paired_round_intervals": intervals}


def identity(measurement):
    return {
        "binary": sha256_file(measurement.binary),
        "fixture": sha256_file(measurement.fixture),
        "worker_source": sha256_file(
            Path(
                "crates/calc-flow-connectors/examples/stream_parquet_parts_benchmark.rs"
            )
        ),
        "file_sink": sha256_file(Path("crates/calc-flow-connectors/src/file_sink.rs")),
        "lockfile": sha256_file(Path("Cargo.lock")),
        "harness": sha256_file(Path(__file__)),
    }


def new_manifest(measurement):
    git = require_executable("git")
    return {
        "status": "incomplete",
        "revision": command_output([git, "rev-parse", "HEAD"], timeout=15),
        "source_diff_sha256": hashlib.sha256(
            command_output([git, "diff", "HEAD", "--binary"], timeout=15).encode()
        ).hexdigest(),
        "sha256": identity(measurement),
        "engine_cpu": measurement.engine_cpu,
        "observer_cpus": sorted(os.sched_getaffinity(0)),
        "host": list(os.uname()),
        "rows": ROWS,
        "rounds": [],
    }


def collect_rounds(measurement, output, manifest):
    rounds = manifest["rounds"]
    for round_index in range(2):
        round_ = []
        rounds.append(round_)
        for index in range(10):
            order = ("baseline", "candidate")
            if (index + round_index) % 2:
                order = order[::-1]
            pair = {"order": order}
            round_.append(pair)
            for arm in order:
                root = output / f"round-{round_index}-pair-{index}-{arm}"
                pair[arm] = run_worker(measurement, root, arm)
                save_results(output, manifest)


def save_results(output, manifest):
    (output / "results.json").write_text(json.dumps(manifest, indent=2) + "\n")


def collect(binary, output, engine_cpu):
    overall = time.monotonic()
    deadline = overall + BUDGET_SECONDS
    output.mkdir(parents=True)
    fixture = output / "input.json"
    write_input(fixture)
    measurement = Measurement(binary, fixture, engine_cpu, deadline)
    manifest = new_manifest(measurement)
    try:
        for arm in ("baseline", "candidate"):
            run_worker(measurement, output / f"warmup-{arm}", arm)
        collect_rounds(measurement, output, manifest)
        if identity(measurement) != manifest["sha256"]:
            raise ValueError(
                "benchmark input, source, or binary changed during the run"
            )
        manifest["summary"] = summarize(manifest["rounds"])
        manifest["status"] = "complete"
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - overall
        save_results(output, manifest)
    print(json.dumps(manifest["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine-cpu", type=int, required=True)
    args = parser.parse_args()
    collect(args.binary.resolve(strict=True), args.output.resolve(), args.engine_cpu)


if __name__ == "__main__":
    main()
