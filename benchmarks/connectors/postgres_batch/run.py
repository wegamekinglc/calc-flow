"""Measure a native finite PostgreSQL project with independent psql readback."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import signal
import statistics
import subprocess  # nosec B404
import time
import uuid
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from scripts.toolkit import (
    command_output,
    git_output,
    require_executable,
    sha256_file,
    write_json,
)

ROWS = 4096
SAMPLES = 10
BUDGET = 600
URL = "CALC_FLOW_PG_BENCH_URL"


def observer_environment():
    url = urlsplit(os.environ[URL])
    if (
        url.scheme not in ("postgresql", "postgres")
        or url.hostname not in ("127.0.0.1", "::1", "localhost")
        or not url.username
        or not url.path.strip("/")
        or url.query
    ):
        raise ValueError("expected a loopback PostgreSQL URL without query options")
    return dict(
        os.environ,
        PGHOST=url.hostname,
        PGPORT=str(url.port or 5432),
        PGUSER=unquote(url.username),
        PGPASSWORD=unquote(url.password or ""),
        PGDATABASE=unquote(url.path[1:]),
    )


def query(client, sql):
    command = [str(client), "-X", "-w", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1"]
    # The observer sends module-generated SQL to the trusted local psql.
    return subprocess.run(  # nosec B603  # nosemgrep
        command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
        env=observer_environment(),
        input=sql,
        check=True,
        text=True,
        capture_output=True,
        timeout=15,
        shell=False,
    ).stdout


def prepare(client, table):
    query(
        client,
        f"CREATE TABLE {table} (id BIGINT PRIMARY KEY, "
        "quantity BIGINT, unused TEXT NOT NULL);",
    )
    query(
        client,
        f"INSERT INTO {table} "  # nosec B608
        "SELECT value, CASE WHEN value % 5 = 0 THEN NULL ELSE value % 17 END, "
        "repeat(md5(value::text), 64) "
        f"FROM generate_series(0, {ROWS - 1}) AS fixture(value);",
    )
    copy = (
        f"COPY (SELECT id, quantity FROM {table} WHERE id % 2 = 0 "  # nosec B608
        "ORDER BY id) TO STDOUT CSV;"
    )
    return list(csv.reader(query(client, copy).splitlines()))


@dataclass(frozen=True, slots=True)
class Measurement:
    binary: Path
    engine: str
    table: str
    expected: list[list[str]]
    deadline: float


def watch(worker, target, deadline):
    visible = None
    while time.monotonic() < deadline:
        if visible is None and target.is_file():
            visible = time.monotonic()
        status = worker.poll()
        if status:
            raise RuntimeError(f"worker exited {status} before a verified result")
        if status is not None:
            if not target.is_file():
                raise ValueError("worker exited without publishing a result")
            return visible if visible is not None else time.monotonic()
        time.sleep(0.002)
    raise TimeoutError("benchmark exceeded its measurement budget")


def invoke(command, root, target, deadline):
    with (
        (root / "worker.json").open("w") as stdout,
        (root / "worker.log").open("w") as stderr,
        subprocess.Popen(  # nosec B603  # nosemgrep
            command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            shell=False,
        ) as worker,
    ):
        try:
            return watch(worker, target, deadline)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)


def measure(measurement, root):
    root.mkdir()
    target, usage = root / "rows.csv", root / "usage.csv"
    command = [
        require_executable("taskset"),
        "-c",
        measurement.engine,
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage),
        str(measurement.binary),
        measurement.table,
        str(target),
    ]
    started = time.monotonic()
    visible = invoke(command, root, target, min(measurement.deadline, started + 30))
    with target.open(newline="") as stream:
        rows = sorted(csv.reader(stream), key=lambda row: int(row[0]))
    if rows != measurement.expected or len(rows) != ROWS // 2:
        raise ValueError("worker output differed from the independent SQL oracle")
    finished = time.monotonic()
    receipt = json.loads((root / "worker.json").read_text())
    if receipt["rows"] != len(rows) or not receipt["batches"]:
        raise ValueError("native receipt did not describe the verified drain")
    user, system, rss = map(float, usage.read_text().split(","))
    return {
        **receipt,
        "first_visible_seconds": visible - started,
        "verified_drain_seconds": finished - started,
        "verified_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "cpu_seconds": user + system,
        "max_rss_kib": rss,
    }


def identities(binary):
    return {
        name: sha256_file(path)
        for name, path in {
            "binary": binary,
            "harness": Path(__file__),
            "source": Path("crates/calc-flow-connectors/src/postgresql/finite.rs"),
            "worker": Path(
                "crates/calc-flow-connectors/examples/postgres_batch_benchmark.rs"
            ),
            "lockfile": Path("Cargo.lock"),
        }.items()
    }


def collect(binary, client, output, cpus):
    started = time.monotonic()
    deadline = started + BUDGET
    output.mkdir(parents=True)
    table = f"calc_flow_batch_{uuid.uuid4().hex}"
    samples = []
    report = {
        "status": "incomplete",
        "cases": samples,
        "hashes": identities(binary),
        "revision": git_output(Path.cwd(), "rev-parse", "HEAD"),
        "postgresql": query(client, "SHOW server_version").strip(),
        "rust": command_output([require_executable("rustc"), "--version"], timeout=15),
        "engine": cpus,
        "observer": sorted(os.sched_getaffinity(0)),
        "input_rows": ROWS,
    }
    try:
        expected = prepare(client, table)
        report["fixture_sha256"] = hashlib.sha256(
            json.dumps(expected).encode()
        ).hexdigest()
        measurement = Measurement(binary, cpus, table, expected, deadline)
        measure(measurement, output / "warmup")
        for index in range(SAMPLES):
            samples.append(measure(measurement, output / f"sample-{index}"))
            write_json(output / "results.json", report)
        if identities(binary) != report["hashes"] or time.monotonic() >= deadline:
            raise ValueError("measurement exceeded its budget or changed identity")
        report["medians"] = {
            metric: statistics.median(sample[metric] for sample in samples)
            for metric in (
                "first_visible_seconds",
                "verified_drain_seconds",
                "collect_seconds",
                "cpu_seconds",
                "max_rss_kib",
            )
        }
        report["status"] = "complete"
    finally:
        query(client, f"DROP TABLE IF EXISTS {table};")
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(output / "results.json", report)
    print(json.dumps(report["medians"], indent=2))


def main():
    cli = ArgumentParser(description=__doc__)
    for flag in ("--binary", "--psql", "--output"):
        cli.add_argument(flag, type=Path, required=True)
    cli.add_argument("--cpus", required=True)
    args = cli.parse_args()
    collect(
        args.binary.resolve(strict=True),
        args.psql.absolute(),
        args.output.resolve(),
        args.cpus,
    )


if __name__ == "__main__":
    main()
