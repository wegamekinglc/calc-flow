"""Measure one native MySQL snapshot cut with an independent SQL and Arrow oracle."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import statistics
import subprocess  # nosec B404
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from benchmarks.connectors.batch_mysql.run import MySqlCli, remaining
from scripts.toolkit import command_output, require_executable, sha256_file, write_json

BUDGET = 600
ROWS = 4096
SAMPLES = 10
TABLE = "calc_flow_mysql_snapshot_cut"
CREATE = (
    f"CREATE TABLE {TABLE} (id BIGINT PRIMARY KEY, amount BIGINT NOT NULL)"
    " ENGINE=InnoDB"
)
FILL = """
SET SESSION cte_max_recursion_depth = 4096;
INSERT INTO calc_flow_mysql_snapshot_cut
WITH RECURSIVE fixture (id) AS (
    SELECT 0 UNION ALL SELECT id + 1 FROM fixture WHERE id + 1 < 4096
)
SELECT id, id * 17 FROM fixture
"""
WRITE = """
START TRANSACTION;
UPDATE calc_flow_mysql_snapshot_cut SET amount = 777 WHERE id = 1;
DELETE FROM calc_flow_mysql_snapshot_cut WHERE id = 0;
INSERT INTO calc_flow_mysql_snapshot_cut VALUES (4096, 999);
COMMIT
"""
RESET = """
START TRANSACTION;
UPDATE calc_flow_mysql_snapshot_cut SET amount = 17 WHERE id = 1;
INSERT INTO calc_flow_mysql_snapshot_cut VALUES (0, 0);
DELETE FROM calc_flow_mysql_snapshot_cut WHERE id = 4096;
COMMIT
"""
SELECT = "SELECT id, amount FROM calc_flow_mysql_snapshot_cut ORDER BY id"
SCHEMA = pa.schema(
    [pa.field("id", pa.int64(), False), pa.field("amount", pa.int64(), False)]
)
SOURCE_PATHS = (
    "Cargo.lock",
    "crates/calc-flow-connectors/Cargo.toml",
    "crates/calc-flow-connectors/examples/mysql_snapshot_cut_benchmark.rs",
    "crates/calc-flow-connectors/src/mysql/batch.rs",
    "crates/calc-flow-connectors/src/mysql/config.rs",
    "crates/calc-flow-connectors/src/mysql/mod.rs",
    "crates/calc-flow-connectors/src/mysql/snapshot_cut.rs",
    "crates/calc-flow-connectors/src/mysql/source.rs",
    "crates/calc-flow-connectors/src/mysql/types.rs",
    "benchmarks/connectors/batch_mysql/run.py",
    "benchmarks/connectors/mysql_snapshot_cut/run.py",
)


@dataclass(frozen=True)
class Workload:
    mysql: MySqlCli
    binary: Path
    cpu: str
    deadline: float

    def sql(self, query: str) -> str:
        return self.mysql.execute(query, self.deadline)


def position(workload: Workload) -> dict:
    status = workload.sql("SHOW BINARY LOG STATUS").split("\t")
    if len(status) < 2 or re.fullmatch(r"[\w.-]+", status[0], re.ASCII) is None:
        raise ValueError("unexpected MySQL binlog file or position")
    return {"file": status[0], "offset": int(status[1])}


def observe_commit(workload: Workload, start: dict, output: Path) -> dict:
    end = position(workload)
    if end["file"] != start["file"] or end["offset"] <= start["offset"]:
        raise ValueError("writer did not advance the observed binlog file")
    file, offset = start["file"], start["offset"]
    raw = workload.sql(f"SHOW BINLOG EVENTS IN '{file}' FROM {offset} LIMIT 20")
    (output / "binlog.tsv").write_text(raw + "\n", encoding="utf-8")
    entries = [line.split("\t") for line in raw.splitlines()]
    validate_commit(entries, start, end)
    return end


def validate_commit(entries: list[list[str]], start: dict, end: dict) -> None:
    validate_table_events(entries)
    starts = [int(row[1]) for row in entries]
    ends = [int(row[4]) for row in entries]
    if starts != [start["offset"], *ends[:-1]] or ends[-1] != end["offset"]:
        raise ValueError(
            "post-cut binlog is not contiguous through the verified COMMIT"
        )


def validate_table_events(entries: list[list[str]]) -> None:
    kinds = [row[2] for row in entries]
    changes = [
        kind for kind in kinds if kind in {"Update_rows", "Delete_rows", "Write_rows"}
    ]
    if changes != ["Update_rows", "Delete_rows", "Write_rows"] or kinds[-1:] != ["Xid"]:
        raise ValueError(
            "post-cut binlog is missing the committed insert, update, or delete"
        )
    validate_table_maps([row[5] for row in entries if row[2] == "Table_map"])


def validate_table_maps(tables: list[str]) -> None:
    if len(tables) != 3 or any(not info.endswith(f".{TABLE})") for info in tables):
        raise ValueError("post-cut binlog event does not reference the benchmark table")


def read_rows(workload: Workload, path: Path) -> list[tuple[int, ...]]:
    output = workload.sql(SELECT)
    path.write_text(output + "\n", encoding="utf-8")
    return [tuple(map(int, line.split("\t"))) for line in output.splitlines()]


def expected_rows(*, modified: bool) -> list[tuple[int, int]]:
    if modified:
        return [(1, 777), *((row, row * 17) for row in range(2, ROWS)), (ROWS, 999)]
    return [(row, row * 17) for row in range(ROWS)]


def verify_arrow(path: Path, expected: list[tuple[int, int]]) -> None:
    with pa.memory_map(str(path), "r") as source:
        reader = pa.ipc.open_file(source)
        if not reader.schema.equals(SCHEMA):
            raise ValueError(
                "snapshot Arrow schema differs from the independent oracle"
            )
        pages = [reader.get_batch(index) for index in range(reader.num_record_batches)]
        if any(page.num_rows > 128 for page in pages):
            raise ValueError("snapshot emitted more than its configured page size")
        data = pa.Table.from_batches(pages)
        observed = list(zip(data[0].to_pylist(), data[1].to_pylist(), strict=True))
    if observed != expected:
        raise ValueError("snapshot differs from the pre-commit SQL row order or values")


def worker_command(workload: Workload, output: Path) -> tuple[str, ...]:
    timeout = min(30, remaining(workload.deadline))
    return (
        require_executable("timeout"),
        "--kill-after=1s",
        f"{timeout}s",
        require_executable("taskset"),
        "-c",
        workload.cpu,
        require_executable("/usr/bin/time"),
        "-f",
        "%U,%S,%M",
        "-o",
        str(output / "usage.csv"),
        str(workload.binary),
        str(output),
    )


@contextmanager
def worker(workload: Workload, output: Path) -> Iterator[subprocess.Popen[bytes]]:
    # Executable paths are resolved and the observer owns the output directory.
    argv = worker_command(
        workload, output
    )  # nosemgrep: dangerous-subprocess-use-tainted-env-args
    with (
        (output / "worker.log").open("w", encoding="utf-8") as log,
        subprocess.Popen(  # noqa: S603  # nosec B603  # nosemgrep
            argv,  # nosemgrep
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process,
    ):
        try:
            yield process
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)


def await_cut(workload: Workload, process: subprocess.Popen, output: Path) -> dict:
    receipt = output / "cut.json"
    while not receipt.is_file():
        remaining(workload.deadline)
        if process.poll() is not None:
            raise RuntimeError(
                f"snapshot worker exited before cut, see {output}/worker.log"
            )
        time.sleep(0.002)
    return json.loads(receipt.read_bytes())


def checked_cut(
    workload: Workload, process: subprocess.Popen, output: Path, start: dict, uuid: str
) -> dict:
    cut = await_cut(workload, process, output)
    expected = {**start, "server_uuid": uuid, "primary_key": ["id"]}
    if {key: cut[key] for key in expected} != expected:
        raise ValueError("snapshot cut differs from the independent server position")
    return cut


def run_transaction(workload: Workload, output: Path, uuid: str) -> tuple[dict, dict]:
    start = position(workload)
    with worker(workload, output) as process:
        cut = checked_cut(workload, process, output, start, uuid)
        workload.sql(WRITE)
        (output / "scan").touch(exist_ok=False)
        if process.wait(timeout=remaining(workload.deadline)) != 0:
            raise RuntimeError(f"snapshot worker failed, see {output}/worker.log")
    return cut, observe_commit(workload, start, output)


def sample(workload: Workload, output: Path, uuid: str) -> dict:
    output.mkdir()
    before = expected_rows(modified=False)
    if read_rows(workload, output / "before.tsv") != before:
        raise ValueError("MySQL fixture differs before the cut")
    started = time.monotonic()
    cut, end = run_transaction(workload, output, uuid)
    arrow = output / "result.arrow"
    verify_arrow(arrow, before)
    if read_rows(workload, output / "after.tsv") != expected_rows(modified=True):
        raise ValueError(
            "the concurrent writer did not commit the expected live values"
        )
    elapsed = time.monotonic() - started
    workload.sql(RESET)
    cpu_user, cpu_system, rss_kib = (
        (output / "usage.csv").read_text().strip().split(",")
    )
    receipt = json.loads((output / "worker.log").read_text())
    if receipt["rows"] != ROWS:
        raise ValueError("native worker did not report the verified row count")
    return {
        "cut": cut,
        "after_commit": end,
        "scan_seconds": receipt["scan_seconds"],
        "verified_drain_seconds": elapsed,
        "engine_cpu_seconds": float(cpu_user) + float(cpu_system),
        "engine_peak_rss_bytes": int(rss_kib) * 1024,
        "verified_rows": ROWS,
        "arrow_sha256": sha256_file(arrow),
    }


def identity(binary: Path) -> dict:
    git = require_executable("git")
    return {
        "git_sha": command_output((git, "rev-parse", "HEAD"), timeout=10),
        "binary_sha256": sha256_file(binary),
        "source_sha256": {path: sha256_file(Path(path)) for path in SOURCE_PATHS},
        "rustc": command_output((require_executable("rustc"), "--version"), timeout=10),
        "python": platform.python_version(),
        "pyarrow": pa.__version__,
        "host": platform.uname()._asdict(),
    }


def measure(workload: Workload, report: dict, output: Path) -> None:
    (output / "fixture.mysql.txt").write_text(
        ";\n".join((CREATE, FILL, WRITE, RESET)) + ";\n", encoding="utf-8"
    )
    uuid = workload.sql("SELECT @@GLOBAL.server_uuid")
    report["mysql_server"] = workload.sql("SELECT VERSION()")
    report["mysql_client"] = command_output(
        (workload.mysql.argv[0], "--version"), timeout=10
    )
    workload.sql(CREATE)
    try:
        workload.sql(FILL)
        report["warmup"] = sample(workload, output / "warmup", uuid)
        for index in range(SAMPLES):
            report["samples"].append(sample(workload, output / f"run-{index}", uuid))
    finally:
        # TABLE is the fixed, dedicated benchmark fixture.
        workload.mysql.execute(  # nosemgrep
            f"DROP TABLE {TABLE}",  # nosemgrep
            workload.deadline + 5,
        )


def run(mysql: MySqlCli, binary: Path, output: Path, cpu: str) -> None:
    started = time.monotonic()
    deadline = started + BUDGET
    workload = Workload(mysql, binary, cpu, deadline - 5)
    output.mkdir(parents=True)
    report = {
        "status": "incomplete",
        "samples": [],
        "parameters": {
            "samples": SAMPLES,
            "rows": ROWS,
            "budget_seconds": BUDGET,
            "worker_cpu": cpu,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
        },
        "environment": identity(binary),
    }
    try:
        measure(workload, report, output)
        if report["environment"] != identity(binary):
            raise ValueError(
                "worker, toolchain or benchmark sources changed during the run"
            )
        report["medians"] = {
            "cut_seconds": statistics.median(
                item["cut"]["cut_seconds"] for item in report["samples"]
            ),
            **{
                key: statistics.median(item[key] for item in report["samples"])
                for key in (
                    "scan_seconds",
                    "verified_drain_seconds",
                    "engine_cpu_seconds",
                    "engine_peak_rss_bytes",
                )
            },
        }
        remaining(deadline)
        report["status"] = "complete"
    finally:
        report["elapsed_wall_seconds"] = time.monotonic() - started
        write_json(output / "results.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--mysql", default="mysql")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", required=True)
    args = parser.parse_args()
    run(
        MySqlCli.open(args.mysql),
        args.binary.resolve(strict=True),
        args.output.resolve(),
        args.cpu,
    )


if __name__ == "__main__":
    main()
