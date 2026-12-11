"""Measure MySQL batch collection against an independent SQL and Arrow oracle."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pyarrow as pa

from scripts.toolkit import command_output, require_executable, sha256_file, write_json

BUDGET_SECONDS = 600
SAMPLES = 10
ROWS = 16_384
PAYLOAD_BYTES = 896
TABLE = "calc_flow_mysql_finite_benchmark"
SCHEMA = pa.schema(
    [
        pa.field("id", pa.uint64(), nullable=False),
        pa.field("price", pa.float64(), nullable=False),
    ]
)
CREATE_SQL = f"""
CREATE TABLE {TABLE} (
    id BIGINT UNSIGNED PRIMARY KEY,
    quantity BIGINT NULL,
    price DOUBLE NOT NULL,
    payload VARCHAR(1024) NOT NULL
) ENGINE=InnoDB
"""
INSERT_SQL = f"""
SET SESSION cte_max_recursion_depth = {ROWS};
INSERT INTO {TABLE} (id, quantity, price, payload)
WITH RECURSIVE fixture (id) AS (
    SELECT 0 UNION ALL SELECT id + 1 FROM fixture WHERE id + 1 < {ROWS}
)
SELECT id, IF(MOD(id, 4) = 2, NULL, MOD(id, 4)), id / 4.0,
       REPEAT('x', {PAYLOAD_BYTES})
FROM fixture
"""
ORACLE_SQL = f"""
SELECT id, price FROM {TABLE}
WHERE id >= 8192 AND id < 12288 AND quantity > 2 ORDER BY id
"""
SOURCE_PATHS = (
    "Cargo.lock",
    "crates/calc-flow-connectors/Cargo.toml",
    "crates/calc-flow-connectors/examples/batch_mysql_benchmark.rs",
    "crates/calc-flow-connectors/src/mysql/batch.rs",
    "crates/calc-flow-connectors/src/mysql/config.rs",
    "crates/calc-flow-connectors/src/mysql/mod.rs",
    "crates/calc-flow-connectors/src/mysql/source.rs",
    "crates/calc-flow-connectors/src/mysql/types.rs",
    "crates/calc-flow/src/config/finite.rs",
    "benchmarks/connectors/batch_mysql/run.py",
)


def remaining(deadline: float) -> float:
    available = deadline - time.monotonic()
    if available <= 0:
        raise TimeoutError("MySQL benchmark exhausted its measurement budget")
    return available


@dataclass(frozen=True)
class MySqlCli:
    argv: tuple[str, ...]
    env: dict[str, str]

    @classmethod
    def open(cls, executable: str) -> MySqlCli:
        url = urlsplit(os.environ["CALC_FLOW_MYSQL_BENCH_URL"])
        if (
            url.scheme != "mysql"
            or not url.hostname
            or not url.username
            or not url.path
        ):
            raise ValueError("expected a mysql URL with a host, user, and database")
        argv = (
            require_executable(executable),
            "--no-defaults",
            "--protocol=TCP",
            "--ssl-mode=DISABLED",
            "--get-server-public-key",
            "--batch",
            "--raw",
            "--skip-column-names",
            f"--host={url.hostname}",
            f"--port={url.port or 3306}",
            f"--user={unquote(url.username)}",
            f"--database={unquote(url.path[1:])}",
        )
        return cls(argv, {**os.environ, "MYSQL_PWD": unquote(url.password or "")})

    def execute(self, sql: str, deadline: float) -> str:
        return command_output(
            (*self.argv, "--execute", sql), env=self.env, timeout=remaining(deadline)
        )


def independent_oracle(client: MySqlCli, output: Path, deadline: float) -> pa.Table:
    sizes = client.execute(
        f"SELECT COUNT(*), SUM(OCTET_LENGTH(payload)) FROM {TABLE}", deadline
    )
    if sizes != f"{ROWS}\t{ROWS * PAYLOAD_BYTES}":
        raise ValueError(
            "MySQL fixture differs from the declared row and payload sizes"
        )
    returned = client.execute(ORACLE_SQL, deadline)
    (output / "oracle.tsv").write_text(returned + "\n", encoding="utf-8")
    parsed = [line.split("\t") for line in returned.splitlines()]
    ids = [int(row[0]) for row in parsed]
    prices = [float(row[1]) for row in parsed]
    formula = [(row, row / 4) for row in range(8192, 12288) if row % 4 == 3]
    if list(zip(ids, prices, strict=True)) != formula:
        raise ValueError("independent MySQL query differs from the fixture formula")
    return pa.table({"id": ids, "price": prices}, schema=SCHEMA)


def verify(path: Path, expected: pa.Table) -> None:
    with pa.memory_map(str(path), "r") as source:
        observed = pa.ipc.open_file(source).read_all()
    if not observed.schema.equals(expected.schema):
        raise ValueError(f"result schema differs: {observed.schema}")
    if not observed.sort_by("id").equals(expected):
        raise ValueError("MySQL output differs from the independent query")


def sample(
    binary: Path, cpus: str, output: Path, expected: pa.Table, deadline: float
) -> dict:
    output.mkdir()
    arrow = output / "result.arrow"
    usage = output / "usage.csv"
    timeout = min(30, remaining(deadline))
    argv = (
        require_executable("timeout"),
        "--kill-after=1s",
        f"{timeout}s",
        require_executable("taskset"),
        "-c",
        cpus,
        require_executable("/usr/bin/time"),
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage),
        str(binary),
        str(arrow),
    )
    started = time.monotonic()
    receipt = command_output(argv, timeout=timeout + 2)
    verify(arrow, expected)
    elapsed = time.monotonic() - started
    (output / "worker.log").write_text(receipt + "\n", encoding="utf-8")
    cpu_user, cpu_system, rss_kib = usage.read_text().strip().split(",")
    return {
        "verified_drain_seconds": elapsed,
        "collect_seconds": json.loads(receipt)["collect_seconds"],
        "rows_per_second": expected.num_rows / elapsed,
        "engine_cpu_seconds": float(cpu_user) + float(cpu_system),
        "engine_peak_rss_bytes": int(rss_kib) * 1024,
        "output_sha256": sha256_file(arrow),
        "verified_rows": expected.num_rows,
    }


def source_hashes() -> dict[str, str]:
    return {path: sha256_file(Path(path)) for path in SOURCE_PATHS}


def identity(binary: Path) -> dict:
    git = require_executable("git")
    return {
        "checkout": command_output((git, "rev-parse", "HEAD"), timeout=10),
        "dirty_paths": command_output(
            (git, "status", "--short"), timeout=10
        ).splitlines(),
        "rustc": command_output((require_executable("rustc"), "--version"), timeout=10),
        "binary": str(binary),
        "binary_sha256": sha256_file(binary),
        "source_sha256": source_hashes(),
    }


def run(client: MySqlCli, binary: Path, output: Path, cpus: str) -> None:
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    output.mkdir(parents=True)
    report = {
        "status": "incomplete",
        "parameters": {
            "samples": SAMPLES,
            "input_rows": ROWS,
            "budget_seconds": BUDGET_SECONDS,
            "engine_cpus": cpus,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
        },
        "environment": {
            "host": platform.uname()._asdict(),
            "pyarrow": pa.__version__,
            **identity(binary),
        },
        "samples": [],
    }
    try:
        measure(client, binary, output, cpus, deadline, report)
        remaining(deadline)
        verify_identity(binary, report["environment"])
        report["status"] = "complete"
    finally:
        report["elapsed_wall_seconds"] = time.monotonic() - started
        write_json(output / "results.json", report)


def verify_identity(binary: Path, environment: dict) -> None:
    if sha256_file(binary) != environment["binary_sha256"]:
        raise ValueError("MySQL benchmark executable changed during the run")
    if source_hashes() != environment["source_sha256"]:
        raise ValueError("MySQL benchmark sources changed during the run")


def measure(
    client: MySqlCli,
    binary: Path,
    output: Path,
    cpus: str,
    deadline: float,
    report: dict,
) -> None:
    work_deadline = deadline - 5
    report["mysql_server"] = client.execute("SELECT VERSION()", work_deadline)
    report["mysql_client"] = command_output(
        (client.argv[0], "--version"), timeout=remaining(work_deadline)
    )
    (output / "fixture.sql").write_text(
        CREATE_SQL + ";\n" + INSERT_SQL + ";\n", encoding="utf-8"
    )
    client.execute(CREATE_SQL, work_deadline)
    try:
        client.execute(INSERT_SQL, work_deadline)
        expected = independent_oracle(client, output, work_deadline)
        report["fixture_sha256"] = sha256_file(output / "fixture.sql")
        report["oracle_sha256"] = sha256_file(output / "oracle.tsv")
        report["warmup"] = sample(
            binary, cpus, output / "warmup", expected, work_deadline
        )
        for index in range(SAMPLES):
            observation = sample(
                binary, cpus, output / f"run-{index}", expected, work_deadline
            )
            report["samples"].append(observation)
        report["medians"] = {
            key: statistics.median(item[key] for item in report["samples"])
            for key in (
                "verified_drain_seconds",
                "collect_seconds",
                "rows_per_second",
                "engine_cpu_seconds",
                "engine_peak_rss_bytes",
            )
        }
    finally:
        client.execute(f"DROP TABLE {TABLE}", deadline)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--mysql", default="mysql")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpus", required=True)
    args = parser.parse_args()
    run(
        MySqlCli.open(args.mysql),
        args.binary.resolve(strict=True),
        args.output.resolve(),
        args.cpus,
    )


if __name__ == "__main__":
    main()
