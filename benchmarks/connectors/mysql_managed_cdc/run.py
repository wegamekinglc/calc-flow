"""Measure native managed MySQL CDC with independent SQL and Arrow readback."""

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
from urllib.parse import unquote, urlsplit

import pyarrow as pa

from benchmarks.connectors.batch_mysql.run import MySqlCli, remaining
from scripts.toolkit import command_output, require_executable, sha256_file, write_json

BUDGET_SECONDS = 600
SAMPLE_TIMEOUT_SECONDS = 40
SAMPLES = 10
SNAPSHOT_ROWS = 512
MAX_BATCH_ROWS = SNAPSHOT_ROWS
MAX_ID = (1 << 64) - 1
TABLE = "calc_flow_managed_cdc_bench"
CREATE = """
CREATE TABLE calc_flow_managed_cdc_bench (
    id BIGINT UNSIGNED PRIMARY KEY,
    body TEXT COLLATE utf8mb4_0900_ai_ci NOT NULL
) ENGINE=InnoDB
"""
FILL = """
INSERT INTO calc_flow_managed_cdc_bench (id, body)
WITH RECURSIVE fixture (id) AS (
    SELECT 0 UNION ALL SELECT id + 1 FROM fixture WHERE id + 1 < 512
)
SELECT id, CONCAT('initial-', id) FROM fixture
"""
COMMIT = """
START TRANSACTION;
INSERT INTO calc_flow_managed_cdc_bench
VALUES (512, 'inserted-雪'), (18446744073709551615, 'largest');
UPDATE calc_flow_managed_cdc_bench SET body = 'updated-🌱' WHERE id = 1;
DELETE FROM calc_flow_managed_cdc_bench WHERE id = 0;
COMMIT
"""
RESET = """
START TRANSACTION;
DELETE FROM calc_flow_managed_cdc_bench WHERE id IN (512, 18446744073709551615);
UPDATE calc_flow_managed_cdc_bench SET body = 'initial-1' WHERE id = 1;
INSERT INTO calc_flow_managed_cdc_bench VALUES (0, 'initial-0');
COMMIT
"""
SELECT = "SELECT id, HEX(body) FROM calc_flow_managed_cdc_bench ORDER BY id"
SCHEMA = pa.schema(
    [
        pa.field("op", pa.string(), nullable=False),
        pa.field("before_id", pa.uint64()),
        pa.field("before_value", pa.string()),
        pa.field("after_id", pa.uint64()),
        pa.field("after_value", pa.string()),
    ]
)
SOURCE_PATHS = (
    "Cargo.lock",
    "crates/calc-flow-connectors/Cargo.toml",
    "crates/calc-flow-connectors/examples/mysql_managed_cdc_benchmark.rs",
    "crates/calc-flow-connectors/src/mysql/mod.rs",
    "crates/calc-flow-connectors/src/mysql/snapshot_cut.rs",
    "crates/calc-flow-connectors/src/mysql/batch.rs",
    "crates/calc-flow/src/config.rs",
    "crates/calc-flow/src/continuous.rs",
    "benchmarks/connectors/batch_mysql/run.py",
    "benchmarks/connectors/mysql_managed_cdc/run.py",
)
CHANGE_ROWS = (
    ("insert", None, None, 512, "inserted-雪"),
    ("insert", None, None, MAX_ID, "largest"),
    ("update", 1, "initial-1", 1, "updated-🌱"),
    ("delete", 0, "initial-0", None, None),
)
STAGE_METRICS = ("first_seconds", "drain_seconds", "checkpoint_seconds")


@dataclass(frozen=True)
class Workload:
    sql_client: MySqlCli
    binary: Path
    engine_cpu: int
    deadline: float

    def sql(self, query: str) -> str:
        return self.sql_client.execute(query, self.deadline)


def sql_client(executable: str, ca: Path) -> MySqlCli:
    url = urlsplit(os.environ["CALC_FLOW_MYSQL_CDC_BENCH_SQL_URL"])
    if url.scheme != "mysql" or not all((url.hostname, url.username, url.path[1:])):
        raise ValueError("expected independent mysql URL with host, user, and database")
    argv = (
        require_executable(executable),
        "--no-defaults",
        "--protocol=TCP",
        "--ssl-mode=VERIFY_IDENTITY",
        f"--ssl-ca={ca}",
        "--default-character-set=utf8mb4",
        "--batch",
        "--raw",
        "--skip-column-names",
        f"--host={url.hostname}",
        f"--port={url.port or 3306}",
        f"--user={unquote(url.username or '')}",
        f"--database={unquote(url.path[1:])}",
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in ("CALC_FLOW_MYSQL_CDC_BENCH_URL", "CALC_FLOW_MYSQL_CDC_BENCH_SQL_URL")
    }
    env["MYSQL_PWD"] = unquote(url.password or "")
    return MySqlCli(argv, env)


def position(workload: Workload) -> dict:
    fields = workload.sql("SHOW BINARY LOG STATUS").split("\t")
    if len(fields) < 2 or re.fullmatch(r"[A-Za-z0-9_.-]+\.[0-9]{6}", fields[0]) is None:
        raise ValueError("unexpected MySQL binlog file or position")
    return {"file": fields[0], "offset": int(fields[1])}


def commit_position(workload: Workload, start: dict, path: Path) -> dict:
    end = position(workload)
    if end["file"] != start["file"] or end["offset"] <= start["offset"]:
        raise ValueError("writer did not advance the observed binlog file")
    file, offset = start["file"], start["offset"]
    raw = workload.sql(f"SHOW BINLOG EVENTS IN '{file}' FROM {offset} LIMIT 12")
    path.write_text(raw + "\n", encoding="utf-8")
    verify_binlog(raw, start, end)
    return end


def verify_binlog(raw: str, start: dict, end: dict) -> None:
    events = [line.split("\t", 5) for line in raw.splitlines()]
    kinds = [row[2] for row in events]
    if kinds[:1] not in (["Anonymous_Gtid"], ["Gtid"]):
        raise ValueError("expected one independent binlog transaction group")
    if (
        kinds[1:2] != ["Transaction_payload"]
        or "compression='ZSTD'" not in events[1][5]
    ):
        raise ValueError(
            "independent binlog read did not find a compressed ZSTD payload"
        )
    verify_compressed_rows(events[2:], kinds[2:], end["offset"])
    verify_physical_positions(events[:2], start["offset"], end["offset"])


def verify_physical_positions(events: list[list[str]], start: int, end: int) -> None:
    begins = [int(row[1]) for row in events]
    ends = [int(row[4]) for row in events]
    if (begins, ends[1]) != ([start, ends[0]], end):
        raise ValueError("independent binlog records do not end at the commit position")


def verify_compressed_rows(events: list[list[str]], kinds: list[str], end: int) -> None:
    # SHOW BINLOG EVENTS expands a ZSTD event as virtual rows at its end.
    expected = [
        "Query",
        "Table_map",
        "Write_rows",
        "Table_map",
        "Update_rows",
        "Table_map",
        "Delete_rows",
        "Xid",
    ]
    if kinds != expected:
        raise ValueError(
            "independent compressed row event stream has an unexpected shape"
        )
    if any((int(row[1]), int(row[4])) != (end, end) for row in events):
        raise ValueError(
            "virtual row events differ from the compressed commit boundary"
        )
    maps = (row[5] for row in events if row[2] == "Table_map")
    if not all(info.endswith(f".{TABLE})") for info in maps):
        raise ValueError("compressed row events do not refer to the benchmark table")


def read_sql(workload: Workload, path: Path) -> list[tuple[int, str]]:
    result = workload.sql(SELECT)
    path.write_text(result + "\n", encoding="utf-8")
    return [
        (int(key), bytes.fromhex(body).decode("utf-8"))
        for key, body in (row.split("\t") for row in result.splitlines())
    ]


def verify_arrow(path: Path, expected: list[tuple]) -> None:
    with pa.memory_map(str(path), "r") as source:
        reader = pa.ipc.open_file(source)
        if not reader.schema.equals(SCHEMA):
            raise ValueError("managed CDC Arrow schema differs from the oracle")
        batches = [
            reader.get_batch(index) for index in range(reader.num_record_batches)
        ]
        if any(batch.num_rows > MAX_BATCH_ROWS for batch in batches):
            raise ValueError("managed CDC exceeded its configured batch admission")
        table = pa.Table.from_batches(batches, schema=SCHEMA)
    rows = list(zip(*(column.to_pylist() for column in table.columns), strict=True))
    if rows != expected:
        raise ValueError(f"{path.name} differs from the SQL and ordered image oracle")


def sql_after(initial: list[tuple[int, str]]) -> list[tuple[int, str]]:
    return [(1, "updated-🌱"), *initial[2:], (512, "inserted-雪"), (MAX_ID, "largest")]


def verify_snapshot(path: Path, initial: list[tuple[int, str]]) -> None:
    verify_arrow(path, [("snapshot", None, None, key, body) for key, body in initial])


def worker_argv(workload: Workload, output: Path) -> tuple[str, ...]:
    return (
        require_executable("taskset"),
        "-c",
        str(workload.engine_cpu),
        require_executable("/usr/bin/time"),
        "-f",
        "%U,%S,%M",
        "-o",
        str(output / "usage.csv"),
        str(workload.binary),
        str(output),
    )


def stop_worker(process: subprocess.Popen[bytes]) -> None:
    if process.poll() == 0:
        return
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    # Settle the owned process group even when the time wrapper exits first.
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=0.5)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=1)


@contextmanager
def worker(workload: Workload, output: Path) -> Iterator[subprocess.Popen[bytes]]:
    # Only a locally resolved executable and a fresh evidence path reach argv.
    argv = worker_argv(
        workload, output
    )  # nosemgrep: dangerous-subprocess-use-tainted-env-args
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "CALC_FLOW_MYSQL_CDC_BENCH_SQL_URL"
    }
    with (
        (output / "worker.log").open("w", encoding="utf-8") as log,
        subprocess.Popen(  # noqa: S603  # nosec B603  # nosemgrep
            argv,  # nosemgrep
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        ) as process,
    ):
        try:
            yield process
        finally:
            stop_worker(process)


def snapshot_epoch(workload: Workload, process: subprocess.Popen, output: Path) -> int:
    receipt = output / "snapshot.json"
    while not receipt.is_file():
        remaining(workload.deadline)
        if process.poll() is not None:
            raise RuntimeError(
                f"worker exited before checkpoint, see {output}/worker.log"
            )
        time.sleep(0.002)
    return json.loads(receipt.read_bytes())["epoch"]


def verify_checkpoint(
    output: Path, epoch: int, position: dict, server_uuid: str
) -> dict:
    manifests = list(
        (output / "state").glob(f"manifests/*/manifests/epoch-{epoch}.json")
    )
    if len(manifests) != 1:
        raise ValueError("expected exactly one durable managed manifest for the epoch")
    manifest_path = manifests[0]
    manifest = json.loads(manifest_path.read_bytes())
    cursor = manifest["sources"]["input"]["cursor"]["payload"]
    if not all(
        cursor[key] == value
        for key, value in {**position, "server_uuid": server_uuid}.items()
    ):
        raise ValueError("durable cursor differs from the independent MySQL cut")
    write_json(output / f"checkpoint-{epoch}.json", manifest)
    return {"epoch": epoch, "cursor": cursor, "sha256": sha256_file(manifest_path)}


def drive(workload: Workload, output: Path, uuid: str) -> tuple[dict, dict, dict]:
    start = position(workload)
    with worker(workload, output) as process:
        epoch = snapshot_epoch(workload, process, output)
        snapshot = verify_checkpoint(output, epoch, start, uuid)
        workload.sql(COMMIT)
        end = commit_position(workload, start, output / "binlog.tsv")
        (output / "writer-committed").touch(exist_ok=False)
        if process.wait(timeout=remaining(workload.deadline)) != 0:
            raise RuntimeError(f"benchmark worker failed, see {output}/worker.log")
    receipt = json.loads((output / "worker.log").read_bytes())
    change_epoch = receipt["restore_and_cdc"]["epoch"]
    if receipt["snapshot"]["epoch"] != epoch or change_epoch <= epoch:
        raise ValueError("worker did not restore and advance the initial epoch")
    change = verify_checkpoint(output, change_epoch, end, uuid)
    return snapshot, change, receipt


def sample(workload: Workload, output: Path, uuid: str) -> dict:
    output.mkdir()
    initial = read_sql(workload, output / "before.tsv")
    if initial != [(key, f"initial-{key}") for key in range(SNAPSHOT_ROWS)]:
        raise ValueError("SQL fixture differs from the declared initial rows")
    started = time.monotonic()
    snapshot, change, receipt = drive(workload, output, uuid)
    return completed_sample(
        workload, output, initial, snapshot, change, receipt, started
    )


def completed_sample(
    workload: Workload,
    output: Path,
    initial: list[tuple[int, str]],
    snapshot: dict,
    changes: dict,
    receipt: dict,
    started: float,
) -> dict:
    verify_snapshot(output / "snapshot.arrow", initial)
    verify_arrow(output / "changes.arrow", list(CHANGE_ROWS))
    if read_sql(workload, output / "after.tsv") != sql_after(initial):
        raise ValueError("live SQL rows differ from the declared committed changes")
    verified_seconds = time.monotonic() - started
    workload.sql(RESET)
    return {
        **sample_metrics(output, receipt, verified_seconds),
        "snapshot_checkpoint": snapshot,
        "change_checkpoint": changes,
        "snapshot_arrow_sha256": sha256_file(output / "snapshot.arrow"),
        "changes_arrow_sha256": sha256_file(output / "changes.arrow"),
    }


def sample_metrics(output: Path, receipt: dict, verified_seconds: float) -> dict:
    user, system, rss_kib = (output / "usage.csv").read_text().strip().split(",")
    return {
        f"{stage}_{metric}": receipt[stage][metric]
        for stage in ("snapshot", "restore_and_cdc")
        for metric in STAGE_METRICS
    } | {
        "verified_scenario_seconds": verified_seconds,
        "engine_cpu_seconds": float(user) + float(system),
        "engine_peak_rss_bytes": int(rss_kib) * 1024,
    }


def identity(binary: Path, ca: Path) -> dict:
    cdc = Path("crates/calc-flow-connectors/src/mysql/cdc")
    sources = (*map(Path, SOURCE_PATHS), *sorted(cdc.rglob("*.rs")))
    return {
        "git_sha": command_output(
            (require_executable("git"), "rev-parse", "HEAD"), timeout=5
        ),
        "binary_sha256": sha256_file(binary),
        "source_sha256": {str(path): sha256_file(path) for path in sources},
        "ca_public_sha256": sha256_file(ca),
        "rustc": command_output((require_executable("rustc"), "--version"), timeout=5),
        "python": platform.python_version(),
        "pyarrow": pa.__version__,
        "host": platform.uname()._asdict(),
    }


def server_metadata(workload: Workload) -> dict:
    fields = workload.sql(
        "SELECT VERSION(), @@GLOBAL.server_uuid, @@GLOBAL.binlog_row_image, "
        "@@GLOBAL.binlog_row_metadata, @@GLOBAL.binlog_transaction_compression"
    ).split("\t")
    if len(fields) != 5 or fields[2:] != ["FULL", "FULL", "1"]:
        raise ValueError("expected MySQL full row image and metadata with compression")
    status = workload.sql("SHOW SESSION STATUS LIKE 'Ssl_cipher'").split("\t")
    if len(status) != 2 or not status[1]:
        raise ValueError("independent SQL client is not using TLS")
    version, uuid, *_ = fields
    return {
        "version": version,
        "server_uuid": uuid,
        "sql_observer_tls_cipher": status[1],
    }


def measure(workload: Workload, report: dict, output: Path) -> None:
    fixture = output / "fixture.mysql.txt"
    fixture.write_text(
        ";\n".join((CREATE, FILL, COMMIT, RESET)) + ";\n", encoding="utf-8"
    )
    report["fixture_sha256"] = sha256_file(fixture)
    report["mysql"] = server_metadata(workload)
    report["mysql_client"] = command_output(
        (workload.sql_client.argv[0], "--version"), timeout=remaining(workload.deadline)
    )
    workload.sql(CREATE)
    try:
        workload.sql(FILL)
        uuid = report["mysql"]["server_uuid"]
        report["warmup"] = run_sample(workload, output / "warmup", uuid)
        for index in range(SAMPLES):
            report["samples"].append(
                run_sample(workload, output / f"run-{index}", uuid)
            )
    finally:
        workload.sql_client.execute(
            "DROP TABLE calc_flow_managed_cdc_bench", workload.deadline + 5
        )


def run_sample(workload: Workload, output: Path, uuid: str) -> dict:
    bounded = Workload(
        workload.sql_client,
        workload.binary,
        workload.engine_cpu,
        min(workload.deadline, time.monotonic() + SAMPLE_TIMEOUT_SECONDS),
    )
    return sample(bounded, output, uuid)


def summarize(samples: list[dict]) -> dict:
    return {
        key: statistics.median(sample[key] for sample in samples)
        for key in samples[0]
        if key.endswith(("_seconds", "_bytes"))
    }


def run(workload: Workload, ca: Path, output: Path, started: float) -> None:
    output.mkdir(parents=True)
    report = {
        "status": "incomplete",
        "samples": [],
        "parameters": {
            "samples": SAMPLES,
            "snapshot_rows": SNAPSHOT_ROWS,
            "change_rows": len(CHANGE_ROWS),
            "budget_seconds": BUDGET_SECONDS,
            "worker_cpu": workload.engine_cpu,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
        },
    }
    try:
        report["environment"] = identity(workload.binary, ca)
        measure(workload, report, output)
        if report["environment"] != identity(workload.binary, ca):
            raise ValueError("benchmark binary, sources or environment changed")
        report["medians"] = summarize(report["samples"])
        remaining(started + BUDGET_SECONDS)
        report["status"] = "complete"
        report_medians(report)
    finally:
        report["elapsed_wall_seconds"] = time.monotonic() - started
        write_json(output / "results.json", report)


def report_medians(report: dict) -> None:
    medians = report["medians"]
    snapshot = medians["snapshot_drain_seconds"] * 1000
    restored = medians["restore_and_cdc_drain_seconds"] * 1000
    verified = medians["verified_scenario_seconds"] * 1000
    print(
        f"Verified {len(report['samples'])} managed MySQL CDC samples. "
        f"Median snapshot drain {snapshot:.2f} ms, "
        f"restore and CDC drain {restored:.2f} ms, "
        f"full verified scenario {verified:.2f} ms."
    )


def interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGTERM, interrupt)
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument(
        "--mysql", default=os.environ.get("CALC_FLOW_MYSQL_CDC_BENCH_CLI", "mysql")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--observer-cpu", type=int, required=True)
    args = parser.parse_args()
    if args.cpu == args.observer_cpu:
        parser.error("worker and observer must use distinct CPUs")
    os.sched_setaffinity(0, {args.observer_cpu})
    ca = Path(os.environ["CALC_FLOW_MYSQL_CDC_BENCH_TLS_CA"]).resolve(strict=True)
    workload = Workload(
        sql_client(args.mysql, ca),
        args.binary.resolve(strict=True),
        args.cpu,
        started + BUDGET_SECONDS - 5,
    )
    run(workload, ca, args.output.resolve(), started)


if __name__ == "__main__":
    main()
