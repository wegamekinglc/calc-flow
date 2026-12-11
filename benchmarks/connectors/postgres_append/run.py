"""Measure ordinary native PostgreSQL append with independent committed readback."""

from __future__ import annotations

import contextlib
import csv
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
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import (
    command_output,
    git_output,
    require_executable,
    sha256_file,
    write_json,
)

ROWS = 8192
BATCH_ROWS = 1024
STATEMENT_ROWS = {"baseline": 1, "candidate": 256}
ROUNDS = 2
PAIRS = 10
BUDGET_SECONDS = 600
SOURCE_FILES = (
    "crates/calc-flow-connectors/src/postgresql.rs",
    "crates/calc-flow-connectors/src/postgresql/append.rs",
    "crates/calc-flow-connectors/src/database_types.rs",
    "crates/calc-flow-connectors/examples/postgres_append_benchmark.rs",
)
PG_BENCH_URL = "CALC_FLOW_PG_BENCH_URL"


def database_environment() -> dict[str, str]:
    endpoint = urlsplit(os.environ[PG_BENCH_URL])
    options = parse_qs(endpoint.query)
    if (
        endpoint.scheme not in ("postgresql", "postgres")
        or endpoint.hostname not in ("localhost", "127.0.0.1", "::1")
        or not endpoint.username
        or not endpoint.path.strip("/")
        or options.keys() - {"sslmode"}
    ):
        raise ValueError("expected a loopback PostgreSQL URL with user and database")
    return dict(
        os.environ,
        PGHOST=endpoint.hostname,
        PGPORT=str(endpoint.port or 5432),
        PGUSER=unquote(endpoint.username),
        PGPASSWORD=unquote(endpoint.password or ""),
        PGDATABASE=unquote(endpoint.path[1:]),
        PGSSLMODE=options.get("sslmode", ["prefer"])[0],
    )


def query(client: Path, sql: str, timeout: float = 10.0) -> str:
    env = database_environment()
    # The trusted local PostgreSQL client reads fixed benchmark SQL on stdin.
    command = [str(client), "-X", "-w", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1"]
    return subprocess.run(  # nosec B603  # nosemgrep
        command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
        env=env,
        input=sql,
        text=True,
        stdout=subprocess.PIPE,
        timeout=timeout,
        check=True,
    ).stdout


def expected() -> list[tuple[str, str, str]]:
    return [
        (str(id_), f"row-{id_:06}", str(id_ % 13) if id_ % 5 else "")
        for id_ in range(ROWS)
    ]


def verify(output: str, rows: list[tuple[str, str, str]]) -> str:
    if [tuple(row) for row in csv.reader(output.splitlines())] != rows:
        raise ValueError(
            "external PostgreSQL readback differs from the ordered fixture"
        )
    return hashlib.sha256(output.encode()).hexdigest()


def run_worker(args: list[str], root: Path, timeout: float) -> None:
    # The operator supplies a trusted executable built from this checkout.
    with (
        (root / "worker.json").open("w") as stdout,
        (root / "worker.log").open("w") as stderr,
        subprocess.Popen(  # nosec B603  # nosemgrep
            args,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            stdout=stdout,
            stderr=stderr,
            text=True,
            start_new_session=True,
        ) as worker,
    ):
        try:
            worker.wait(timeout=timeout)
            if worker.returncode:
                raise RuntimeError(f"append worker exited {worker.returncode}")
            with contextlib.suppress(ProcessLookupError):
                os.killpg(worker.pid, 0)
                raise RuntimeError("append worker left a live process group")
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)


def require_remaining(deadline: float, seconds: float) -> float:
    remaining = min(deadline - time.monotonic(), seconds)
    if remaining <= 0:
        raise TimeoutError("PostgreSQL benchmark budget expired")
    return remaining


@dataclass(frozen=True, slots=True)
class Measurement:
    binary: Path
    client: Path
    table: str
    rows: list[tuple[str, str, str]]
    cpus: str
    deadline: float


def measure(measurement: Measurement, arm: str, output: Path) -> dict:
    client, table, deadline = (
        measurement.client,
        measurement.table,
        measurement.deadline,
    )
    output.mkdir()
    # The table name is generated locally as a fixed prefix plus hex digits.
    query(client, f"TRUNCATE {table};", require_remaining(deadline, 10))
    usage_path = output / "usage.csv"
    command = [
        require_executable("taskset"),
        "-c",
        measurement.cpus,
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage_path),
        str(measurement.binary),
        table,
        str(ROWS),
        str(BATCH_ROWS),
        str(STATEMENT_ROWS[arm]),
    ]
    started = time.monotonic()
    run_worker(command, output, require_remaining(deadline, 15))
    result = query(
        client,
        f"COPY (SELECT id, label, quantity FROM {table} ORDER BY id) TO STDOUT CSV;",  # nosec B608
        require_remaining(deadline, 10),
    )
    digest = verify(result, measurement.rows)
    elapsed = time.monotonic() - started
    reported = json.loads((output / "worker.json").read_text())
    if (
        reported["rows"] != ROWS
        or reported["committed_writes"] != ROWS // BATCH_ROWS
        or reported["statement_rows"] != STATEMENT_ROWS[arm]
        or not 0 < reported["first_commit_seconds"] <= reported["commits_seconds"]
    ):
        raise ValueError("append worker receipt differs from the prescribed workload")
    user, system, rss = usage_path.read_text().strip().split(",")
    return {
        **reported,
        "arm": arm,
        "launch_monotonic_seconds": started,
        "verified_drain_seconds": elapsed,
        "verified_rows": len(measurement.rows),
        "verified_rows_per_second": len(measurement.rows) / elapsed,
        "verified_sha256": digest,
        "engine_cpu_seconds": float(user) + float(system),
        "engine_peak_rss_bytes": int(rss) * 1024,
    }


def summarize(rounds: list[list[dict]]) -> dict:
    intervals = [
        paired_round(
            [pair["baseline"]["verified_drain_seconds"] for pair in round_],
            [pair["candidate"]["verified_drain_seconds"] for pair in round_],
        )
        for round_ in rounds
    ]
    medians = {
        arm: median_metrics([pair[arm] for round_ in rounds for pair in round_])
        for arm in STATEMENT_ROWS
    }
    return {"paired_round_intervals": intervals, "medians": medians}


def median_metrics(samples: list[dict]) -> dict[str, float]:
    return {
        metric: statistics.median(sample[metric] for sample in samples)
        for metric in (
            "verified_drain_seconds",
            "verified_rows_per_second",
            "first_commit_seconds",
            "commits_seconds",
            "engine_peak_rss_bytes",
            "engine_cpu_seconds",
        )
    }


def new_report(measurement, binary_hash, source_hashes):
    return {
        "status": "incomplete",
        "parameters": {
            "rows": ROWS,
            "rows_per_batch": BATCH_ROWS,
            "rows_per_statement": STATEMENT_ROWS,
            "pairs_per_round": PAIRS,
            "rounds": ROUNDS,
            "budget_seconds": BUDGET_SECONDS,
            "engine_cpus": measurement.cpus,
            "durability": "synchronous_commit=on, fsync=on",
            "visibility": "external SQL readback after worker commits and exits",
            "worker_cpu_rss_scope": "native worker process",
        },
        "environment": {
            "host": platform.platform(),
            "python": platform.python_version(),
            "postgresql_client": command_output(
                [str(measurement.client), "--version"], timeout=15
            ),
            "rustc": command_output(
                [require_executable("rustc"), "--version"], timeout=15
            ),
            "observer_cpus": sorted(os.sched_getaffinity(0)),
            "workspace_head": git_output(Path.cwd(), "rev-parse", "HEAD"),
            "working_changes": git_output(Path.cwd(), "status", "--short"),
            "binary_sha256": binary_hash,
            "source_sha256": source_hashes,
            "harness_sha256": sha256_file(Path(__file__)),
            "lockfile_sha256": sha256_file(Path("Cargo.lock")),
            "fixture_sha256": hashlib.sha256(
                json.dumps(measurement.rows).encode()
            ).hexdigest(),
        },
        "rounds": [],
    }


def prepare_database(measurement, report):
    client, table = measurement.client, measurement.table
    settings = query(
        client,
        "SELECT current_setting('server_version'), "
        "current_setting('synchronous_commit'), current_setting('fsync'), "
        "current_setting('server_encoding'), current_setting('wal_level');",
    ).strip()
    version, sync_commit, fsync, encoding, wal_level = settings.split("|")
    report["environment"]["postgresql_version"] = version
    report["environment"]["postgresql_server_encoding"] = encoding
    report["environment"]["postgresql_wal_level"] = wal_level
    if (sync_commit, fsync) != ("on", "on"):
        raise ValueError("benchmark requires synchronous_commit and fsync enabled")
    query(
        client,
        f"CREATE TABLE {table} ("  # nosec B608
        "id BIGINT PRIMARY KEY, label TEXT NOT NULL, quantity BIGINT);",
    )


def collect_rounds(measurement, output, report):
    report["warmup"] = [
        measure(measurement, arm, output / f"warm-{arm}") for arm in STATEMENT_ROWS
    ]
    for round_number in range(ROUNDS):
        round_ = []
        report["rounds"].append(round_)
        for pair_number in range(PAIRS):
            pair = {}
            round_.append(pair)
            arms = tuple(STATEMENT_ROWS)
            if (round_number + pair_number) % 2:
                arms = arms[::-1]
            for arm in arms:
                root = output / f"round-{round_number}-pair-{pair_number}-{arm}"
                pair[arm] = measure(measurement, arm, root)
                write_json(output / "results.json", report)


def run(binary: Path, client: Path, output: Path, cpus: str) -> None:
    started = time.monotonic()
    deadline = started + BUDGET_SECONDS
    output.mkdir(parents=True)
    report_path = output / "results.json"
    rows = expected()
    binary_hash = sha256_file(binary)
    source_hashes = {name: sha256_file(Path(name)) for name in SOURCE_FILES}
    table = f"calc_flow_append_{uuid.uuid4().hex}"
    measurement = Measurement(binary, client, table, rows, cpus, deadline)
    report = new_report(measurement, binary_hash, source_hashes)
    try:
        prepare_database(measurement, report)
        try:
            collect_rounds(measurement, output, report)
        finally:
            query(client, f"DROP TABLE {table};")
        require_remaining(deadline, 1)
        if sha256_file(binary) != binary_hash or any(
            sha256_file(Path(name)) != digest for name, digest in source_hashes.items()
        ):
            raise ValueError("native worker executable or measured source changed")
        report["summary"] = summarize(report["rounds"])
        report["status"] = "complete"
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        report["error"] = str(error)
        raise
    finally:
        report["elapsed_wall_seconds"] = time.monotonic() - started
        write_json(report_path, report)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--psql", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpus", required=True)
    args = parser.parse_args()
    # Debian's psql wrapper dispatches by the invocation basename.
    client = args.psql.absolute()
    if not client.is_file():
        parser.error("--psql must name a PostgreSQL client executable")
    run(
        args.binary.resolve(strict=True),
        client,
        args.output.resolve(),
        args.cpus,
    )


if __name__ == "__main__":
    main()
