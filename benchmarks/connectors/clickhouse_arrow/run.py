"""Paired native ClickHouse snapshot benchmark with independent Arrow readback."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import signal
import statistics
import subprocess  # nosec B404
import threading
import time
import uuid
from argparse import ArgumentParser
from dataclasses import dataclass
from decimal import Decimal
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlencode

import pyarrow as pa

from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import git_output, require_executable, sha256_file, write_json

ROWS = {"scalar": 65533, "decimal": 16381}
PAGE_ROWS = 4096
ROUNDS = 2
PAIRS = 10
BUDGET_SECONDS = 600
PROCESS_SECONDS = 15
POLL_SECONDS = 0.002
ARM = {"baseline": "json_each_row", "candidate": "arrow_stream"}
COLUMNS = ("seq", "id", "quantity", "price", "payload")
SCHEMA = pa.schema(
    [
        pa.field("seq", pa.uint64(), nullable=False),
        pa.field("id", pa.uint64(), nullable=False),
        pa.field("quantity", pa.int32()),
        pa.field("price", pa.float64(), nullable=False),
        pa.field("payload", pa.string(), nullable=False),
    ]
)
SOURCE_FILES = (
    "Cargo.lock",
    "crates/calc-flow/src/config.rs",
    "crates/calc-flow-connectors/src/arrow_schema.rs",
    "crates/calc-flow-connectors/Cargo.toml",
    "crates/calc-flow-connectors/src/clickhouse.rs",
    "crates/calc-flow-connectors/src/clickhouse/arrow_stream.rs",
    "crates/calc-flow-connectors/examples/clickhouse_arrow_benchmark.rs",
    "benchmarks/connectors/clickhouse_arrow/run.py",
)


def query(port: int, sql: bytes, path: str = "/") -> tuple[int, bytes]:
    with contextlib.closing(HTTPConnection("127.0.0.1", port, timeout=10)) as client:
        client.request("POST", path, body=sql)
        response = client.getresponse()
        return response.status, response.read(32 * 1024 * 1024)


def checked_query(port: int, sql: str, **params: str | int) -> bytes:
    encoded = urlencode({f"param_{key}": value for key, value in params.items()})
    status, body = query(port, sql.encode(), f"/?{encoded}")
    if status != 200:
        raise RuntimeError(f"ClickHouse HTTP {status}: {body[:512]!r}")
    return body


class Relay(HTTPServer):
    def __init__(self, upstream: int):
        super().__init__(("127.0.0.1", 0), RelayHandler)
        self.upstream = upstream
        self.observations: list[tuple[bool, int]] = []

    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/"


class RelayHandler(BaseHTTPRequestHandler):
    server: Relay

    def do_POST(self) -> None:  # noqa: N802 — HTTPServer handler interface
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 65536:
            self.send_error(413)
            return
        sql = self.rfile.read(length)
        status, body = query(self.server.upstream, sql, self.path)
        is_page = sql.startswith(b"SELECT seq, id, quantity, price, payload")
        self.server.observations.append((is_page, len(body)))
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        """Leave per-process logs to the benchmark runner."""


@contextlib.contextmanager
def relay_running(upstream: int):
    with Relay(upstream) as relay:
        thread = threading.Thread(target=relay.serve_forever, daemon=True)
        thread.start()
        try:
            yield relay
        finally:
            relay.shutdown()
            thread.join()


def prepare_fixture(port: int, table: str, profile: str) -> tuple[pa.Table, str]:
    schema = SCHEMA
    definition = ""
    values = ""
    observed_columns = ", ".join(COLUMNS)
    if profile == "decimal":
        schema = schema.append(pa.field("amount", pa.decimal128(38, 6)))
        definition = ", amount Nullable(Decimal(38, 6))"
        values = (
            ", if(number % 5 = 0, NULL, toDecimal128(concat("
            "if(number % 2 = 0, '', '-'), toString(9007199254740993 + number),"
            "'.', leftPad(toString(((number + 1) * 61) % 1000000), 6, '0')), 6))"
        )
        observed_columns += ", toString(amount)"
    checked_query(
        port,
        "CREATE TABLE {table:Identifier} "
        "(seq UInt64, id UInt64, quantity Nullable(Int32), "
        f"price Float64, payload String{definition}) ENGINE=Memory",
        table=table,
    )
    # Profile fragments are fixed locally. ClickHouse binds the table and row count.
    checked_query(
        port,
        "INSERT INTO {table:Identifier} SELECT intDiv(number, 3), number, "  # nosec B608
        "if(number % 5 = 0, NULL, toInt32(number % 37) - 18), "
        f"number / 8, repeat(char(toUInt8(97 + number % 26)), 128){values} "
        "FROM numbers({rows:UInt64})",
        table=table,
        rows=ROWS[profile],
    )
    # Only the fixed oracle projection varies by profile. The table is bound.
    raw = checked_query(
        port,
        f"SELECT {observed_columns} FROM {{table:Identifier}} "  # nosec B608
        "ORDER BY seq, id "
        "SETTINGS output_format_json_quote_64bit_integers = 0 "
        "FORMAT JSONCompactEachRow",
        table=table,
    )
    independent = [oracle_row(line, profile) for line in raw.splitlines()]
    if len(independent) != ROWS[profile] or any(
        row != expected_row(index, profile) for index, row in enumerate(independent)
    ):
        raise ValueError(
            "independent ClickHouse readback differs from the fixture formula"
        )
    columns = zip(*independent, strict=True)
    return pa.table(
        dict(zip(schema.names, columns, strict=True)), schema=schema
    ), hashlib.sha256(raw).hexdigest()


def oracle_row(line: bytes, profile: str) -> list:
    values = json.loads(line)
    if profile == "decimal" and values[-1] is not None:
        values[-1] = Decimal(values[-1])
    return values


def expected_row(index: int, profile: str) -> list[int | float | str | Decimal | None]:
    values = [
        index // 3,
        index,
        None if index % 5 == 0 else index % 37 - 18,
        index / 8,
        chr(97 + index % 26) * 128,
    ]
    if profile == "decimal":
        values.append(expected_decimal(index))
    return values


def expected_decimal(index: int) -> Decimal | None:
    if index % 5 == 0:
        return None
    sign = "-" if index % 2 else ""
    return Decimal(
        f"{sign}{9007199254740993 + index}.{((index + 1) * 61) % 1000000:06d}"
    )


@dataclass(frozen=True)
class Measurement:
    binary: Path
    output: Path
    table: str
    engine_cpu: int
    expected: pa.Table
    deadline: float
    profile: str


def observe(process, path: Path, deadline: float, started: float) -> float:
    first = None
    while time.monotonic() < deadline:
        if first is None and (path / "first-page").is_file():
            first = time.monotonic() - started
        if process.poll() is not None:
            if process.returncode or first is None:
                raise RuntimeError(
                    f"ClickHouse worker failed or produced no rows at {path}"
                )
            return first
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"ClickHouse worker did not complete at {path}")


def run_worker(
    measurement: Measurement, path: Path, relay: Relay, arm: str
) -> tuple[float, float]:
    args = [
        require_executable("taskset"),
        "-c",
        str(measurement.engine_cpu),
        require_executable("time"),
        "-f",
        "%U,%S,%M",
        "-o",
        str(path / "usage.csv"),
        str(measurement.binary),
        ARM[arm],
        measurement.table,
        str(path),
        measurement.profile,
    ]
    environment = dict(
        os.environ,
        CALC_FLOW_CLICKHOUSE_ARROW_BENCH_URL=relay.endpoint(),
        NO_PROXY="127.0.0.1",
    )
    with (
        (path / "stdout.log").open("wb") as stdout,
        (path / "stderr.log").open("wb") as stderr,
    ):
        started = time.monotonic()
        timeout = min(started + PROCESS_SECONDS, measurement.deadline)
        # The observer launches its local worker directly with argv and no shell.
        with subprocess.Popen(  # nosec B603  # nosemgrep
            args,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            env=environment,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        ) as process:
            try:
                return observe(process, path, timeout, started), started
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)


def verify_result(path: Path, expected: pa.Table) -> None:
    stats = json.loads((path / "stdout.log").read_text())
    expected_pages = (expected.num_rows + PAGE_ROWS - 1) // PAGE_ROWS
    if stats != {"rows": expected.num_rows, "pages": expected_pages}:
        raise ValueError(f"unexpected ClickHouse source receipt: {stats}")
    with pa.memory_map(str(path / "rows.arrow")) as output:
        if not pa.ipc.open_file(output).read_all().equals(expected):
            raise ValueError(
                f"published Arrow rows or schema disagree with the oracle: {path}"
            )


def run_once(
    measurement: Measurement, path: Path, relay: Relay, arm: str
) -> dict[str, float | int]:
    path.mkdir()
    relay.observations.clear()
    first, started = run_worker(measurement, path, relay, arm)
    verify_result(path, measurement.expected)
    elapsed = time.monotonic() - started
    user, system, rss_kib = (path / "usage.csv").read_text().strip().split(",")
    samples = relay.observations.copy()
    page_requests = sum(is_page for is_page, _ in samples)
    if page_requests != (measurement.expected.num_rows + PAGE_ROWS - 1) // PAGE_ROWS:
        raise ValueError(f"wire observer recorded the wrong number of pages at {path}")
    page_bytes = sum(size for is_page, size in samples if is_page)
    control_bytes = sum(size for is_page, size in samples if not is_page)
    write_json(path / "wire.json", samples)
    return {
        "first_visible_seconds": first,
        "verified_drain_seconds": elapsed,
        "engine_cpu_seconds": float(user) + float(system),
        "engine_peak_rss_bytes": int(rss_kib) * 1024,
        "page_body_bytes": page_bytes,
        "page_requests": page_requests,
        "control_body_bytes": control_bytes,
        "verified_rows": measurement.expected.num_rows,
    }


def summarize(rounds: list) -> dict:
    intervals = [
        paired_round(
            [pair["baseline"]["verified_drain_seconds"] for pair in round_],
            [pair["candidate"]["verified_drain_seconds"] for pair in round_],
        )
        for round_ in rounds
    ]
    return {
        "medians": {arm: arm_medians(rounds, arm) for arm in ARM},
        "paired_round_intervals": intervals,
        "verdict": verdict(intervals),
    }


def arm_medians(rounds: list, arm: str) -> dict[str, float]:
    samples = [pair[arm] for round_ in rounds for pair in round_]
    return {
        name: statistics.median(row[name] for row in samples) for name in samples[0]
    }


def verdict(intervals: list[dict]) -> str:
    threshold = 5 + 1e-12
    if all(interval["low"] > threshold for interval in intervals):
        return "regression"
    if any(interval["high"] > threshold for interval in intervals):
        return "inconclusive"
    if all(interval["high"] < -threshold for interval in intervals):
        return "improved"
    return "no-confirmed-regression"


def collect(measurement: Measurement, relay: Relay, report: dict) -> None:
    report["warmup"] = {
        arm: run_once(measurement, measurement.output / f"warmup-{arm}", relay, arm)
        for arm in ARM
    }
    for round_index in range(ROUNDS):
        round_samples: list[dict] = []
        report["rounds"].append(round_samples)
        for pair_index in range(PAIRS):
            order = (
                tuple(ARM)
                if (round_index + pair_index) % 2 == 0
                else tuple(reversed(ARM))
            )
            pair = {}
            for arm in order:
                path = (
                    measurement.output / f"round-{round_index}-pair-{pair_index}-{arm}"
                )
                pair[arm] = run_once(measurement, path, relay, arm)
            round_samples.append(pair)
            write_json(measurement.output / "results.json", report)


def identity(binary: Path) -> dict:
    return {
        "binary_sha256": sha256_file(binary),
        "sources": {name: sha256_file(Path(name)) for name in SOURCE_FILES},
        "checkout": git_output(Path.cwd(), "rev-parse", "HEAD").strip(),
        "dirty_paths": git_output(Path.cwd(), "status", "--short").splitlines(),
    }


def run(
    binary: Path, output: Path, service_port: int, engine_cpu: int, profile: str
) -> None:
    started = time.monotonic()
    if engine_cpu in os.sched_getaffinity(0):
        raise ValueError("observer and engine CPU affinity must be disjoint")
    output.mkdir(parents=True)
    table = f"cf_arrow_bench_{uuid.uuid4().hex}"
    provenance = identity(binary)
    report = {
        "status": "incomplete",
        "identity": provenance,
        "environment": {
            "host": platform.uname()._asdict(),
            "pyarrow": pa.__version__,
            "clickhouse": checked_query(service_port, "SELECT version()")
            .decode()
            .strip(),
            "engine_cpu": engine_cpu,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
        },
        "parameters": {
            "profile": profile,
            "rows": ROWS[profile],
            "page_rows": PAGE_ROWS,
            "pairs": PAIRS,
            "rounds": ROUNDS,
        },
        "rounds": [],
    }
    try:
        expected, digest = prepare_fixture(service_port, table, profile)
        report["identity"]["fixture_sha256"] = digest
        measurement = Measurement(
            binary,
            output,
            table,
            engine_cpu,
            expected,
            started + BUDGET_SECONDS,
            profile,
        )
        with relay_running(service_port) as relay:
            collect(measurement, relay, report)
        report["summary"] = summarize(report["rounds"])
        current_identity = identity(binary)
        if any(provenance[name] != value for name, value in current_identity.items()):
            raise RuntimeError("benchmark source or executable changed")
        report["status"] = "complete"
    finally:
        checked_query(
            service_port, "DROP TABLE IF EXISTS {table:Identifier}", table=table
        )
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
    parser.add_argument("--profile", choices=tuple(ROWS), default="scalar")
    args = parser.parse_args()
    run(
        args.binary.resolve(),
        args.output,
        args.service_port,
        args.engine_cpu,
        args.profile,
    )


if __name__ == "__main__":
    main()
