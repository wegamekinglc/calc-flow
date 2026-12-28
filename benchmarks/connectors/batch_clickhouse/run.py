"""Measure a finite ClickHouse plan with independent SQL and Arrow readback."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import signal
import statistics
import subprocess  # nosec B404
import time
import uuid
from argparse import ArgumentParser
from dataclasses import dataclass
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlencode

import pyarrow as pa

from scripts.toolkit import git_output, require_executable, sha256_file, write_json

ROWS = 16_384
BATCH_ROWS = 1024
SAMPLES = 10
BUDGET_SECONDS = 600
PROCESS_SECONDS = 15
SCHEMA = pa.schema(
    [
        pa.field("id", pa.uint64(), nullable=False),
        pa.field("price", pa.float64(), nullable=False),
    ]
)
SOURCE_PATHS = (
    "Cargo.lock",
    "crates/calc-flow/src/config/finite.rs",
    "crates/calc-flow-connectors/Cargo.toml",
    "crates/calc-flow-connectors/src/clickhouse.rs",
    "crates/calc-flow-connectors/src/clickhouse/finite.rs",
    "crates/calc-flow-connectors/examples/batch_clickhouse_benchmark.rs",
    "benchmarks/connectors/batch_clickhouse/run.py",
)
CREATE_SQL = """CREATE TABLE {table:Identifier} (
    seq UInt64, id UInt64, quantity Nullable(Int32), price Float64, payload String
) ENGINE=Memory"""
INSERT_SQL = """INSERT INTO {table:Identifier}
SELECT intDiv(number, 3), number, if(number % 4 = 2, NULL, toInt32(number % 4)),
       number / 4, repeat(char(toUInt8(97 + number % 26)), 128)
FROM numbers({rows:UInt64})"""
INPUT_SQL = """SELECT seq, id, quantity, price, payload FROM {table:Identifier}
ORDER BY seq, id SETTINGS output_format_json_quote_64bit_integers = 0
FORMAT JSONCompactEachRow"""
ORACLE_SQL = """SELECT id, price FROM {table:Identifier}
WHERE id >= 8192 AND id < 12288 AND quantity > 2
ORDER BY seq, id SETTINGS output_format_json_quote_64bit_integers = 0
FORMAT JSONCompactEachRow"""


def query(port: int, sql: str, **parameters: str | int) -> bytes:
    encoded = urlencode({f"param_{key}": value for key, value in parameters.items()})
    with contextlib.closing(HTTPConnection("127.0.0.1", port, timeout=10)) as client:
        client.request("POST", f"/?{encoded}", body=sql.encode())
        response = client.getresponse()
        body = response.read(32 * 1024 * 1024)
        if response.status != 200:
            raise RuntimeError(f"ClickHouse HTTP {response.status}: {body[:512]!r}")
        return body


def planned_row(index: int) -> list:
    quantity = None if index % 4 == 2 else index % 4
    return [index // 3, index, quantity, index / 4, chr(97 + index % 26) * 128]


def prepare(port: int, table: str) -> tuple[pa.Table, dict]:
    query(port, CREATE_SQL, table=table)
    query(port, INSERT_SQL, table=table, rows=ROWS)
    fixture = query(port, INPUT_SQL, table=table)
    rows = list(map(json.loads, fixture.splitlines()))
    if len(rows) != ROWS or any(
        row != planned_row(id_) for id_, row in enumerate(rows)
    ):
        raise ValueError("ClickHouse fixture differs from the deterministic input")
    oracle = query(port, ORACLE_SQL, table=table)
    expected = [[id_, id_ / 4] for id_ in range(8192, 12288) if id_ % 4 == 3]
    if list(map(json.loads, oracle.splitlines())) != expected:
        raise ValueError(
            "independent ClickHouse query disagrees with the fixture formula"
        )
    ids, prices = zip(*expected, strict=True)
    return pa.table({"id": ids, "price": prices}, schema=SCHEMA), {
        "fixture_sha256": hashlib.sha256(fixture).hexdigest(),
        "oracle_sha256": hashlib.sha256(oracle).hexdigest(),
        "fixture_bytes": len(fixture),
    }


@dataclass(frozen=True)
class Worker:
    binary: Path
    table: str
    port: int
    engine_cpu: int
    deadline: float

    def command(self, target: Path) -> list[str]:
        return [
            require_executable("taskset"),
            "-c",
            str(self.engine_cpu),
            require_executable("time"),
            "-f",
            "%U,%S,%M",
            "-o",
            str(target / "usage.csv"),
            str(self.binary),
            self.table,
            str(target / "rows.arrow"),
        ]

    def run(self, target: Path) -> tuple[float, float]:
        args = self.command(target)
        env = dict(
            os.environ,
            CALC_FLOW_CH_BATCH_BENCH_URL=f"http://127.0.0.1:{self.port}/",
            NO_PROXY="127.0.0.1",
        )
        started = time.monotonic()
        timeout = min(PROCESS_SECONDS, self.deadline - started)
        if timeout <= 0:
            raise TimeoutError("ClickHouse benchmark exceeded its wall-clock budget")
        # The observer launches its local worker with explicit argv and no shell.
        with (
            (target / "stdout.log").open("wb") as stdout,
            (target / "stderr.log").open("wb") as stderr,
            subprocess.Popen(  # nosec B603  # nosemgrep
                args,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
                env=env,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            ) as process,
        ):
            try:
                status = process.wait(timeout=timeout)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
            if status:
                raise RuntimeError(f"ClickHouse worker exited {status} at {target}")
        return started, time.monotonic() - started


def sample(worker: Worker, target: Path, expected: pa.Table) -> dict:
    target.mkdir()
    started, worker_exit = worker.run(target)
    receipt = json.loads((target / "stdout.log").read_text())
    if receipt["rows"] != expected.num_rows:
        raise ValueError(f"ClickHouse receipt has the wrong number of rows at {target}")
    with pa.memory_map(str(target / "rows.arrow")) as output:
        if not pa.ipc.open_file(output).read_all().equals(expected):
            raise ValueError(
                f"ClickHouse output differs from its independent oracle at {target}"
            )
    verified = time.monotonic() - started
    user, system, rss_kib = (target / "usage.csv").read_text().strip().split(",")
    return {
        "collect_seconds": receipt["collect_seconds"],
        "worker_exit_seconds": worker_exit,
        "verified_drain_seconds": verified,
        "engine_cpu_seconds": float(user) + float(system),
        "engine_peak_rss_bytes": int(rss_kib) * 1024,
        "verified_rows": expected.num_rows,
    }


def provenance(binary: Path) -> dict:
    return {
        "binary_sha256": sha256_file(binary),
        "sources": {name: sha256_file(Path(name)) for name in SOURCE_PATHS},
        "checkout": git_output(Path.cwd(), "rev-parse", "HEAD"),
        "dirty_paths": git_output(Path.cwd(), "status", "--short").splitlines(),
    }


def collect(worker: Worker, root: Path, expected: pa.Table, report: dict) -> None:
    report["warmup"] = sample(worker, root / "warmup", expected)
    observations = report["samples"]
    for index in range(SAMPLES):
        observations.append(sample(worker, root / f"sample-{index:02}", expected))
        write_json(root / "results.json", report)
    report["medians"] = {
        key: statistics.median(item[key] for item in observations)
        for key in observations[0]
    }


def run(binary: Path, output: Path, port: int, engine_cpu: int) -> None:
    started = time.monotonic()
    if engine_cpu in os.sched_getaffinity(0):
        raise ValueError("observer and engine CPUs must be disjoint")
    output.mkdir(parents=True)
    table = f"cf_finite_clickhouse_{uuid.uuid4().hex}"
    identity = provenance(binary)
    report = {
        "status": "incomplete",
        "parameters": {"input_rows": ROWS, "page_rows": BATCH_ROWS, "samples": SAMPLES},
        "environment": {
            "clickhouse": query(port, "SELECT version()").decode().strip(),
            "host": platform.uname()._asdict(),
            "pyarrow": pa.__version__,
            "engine_cpu": engine_cpu,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
        },
        "identity": identity,
        "samples": [],
    }
    try:
        expected, hashes = prepare(port, table)
        report["identity"] = identity | hashes
        collect(
            Worker(binary, table, port, engine_cpu, started + BUDGET_SECONDS),
            output,
            expected,
            report,
        )
        if provenance(binary) != identity:
            raise RuntimeError("benchmark executable or checkout changed")
        report["status"] = "complete"
    finally:
        query(port, "DROP TABLE IF EXISTS {table:Identifier}", table=table)
        report["elapsed_wall_seconds"] = time.monotonic() - started
        if report["elapsed_wall_seconds"] > BUDGET_SECONDS:
            report["status"] = "incomplete"
        write_json(output / "results.json", report)
    if report["status"] != "complete":
        raise TimeoutError("ClickHouse benchmark exceeded its wall-clock budget")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--service-port", type=int, required=True)
    parser.add_argument("--engine-cpu", type=int, required=True)
    args = parser.parse_args()
    run(args.binary.resolve(), args.output, args.service_port, args.engine_cpu)


if __name__ == "__main__":
    main()
