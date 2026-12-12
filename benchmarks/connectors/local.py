"""Built-in native source comparisons against a deterministic local fixture."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import http.server
import json
import os
import signal
import socket

# Local fixture process management uses argv and the launcher contract.
import subprocess  # nosec B404
import sys
import time
from pathlib import Path
from typing import NamedTuple

import clickhouse
import external

ASSETS = Path(__file__).resolve().parent
PARQUET_ROWS = 8192
COLUMNS = "id BIGINT, ts BIGINT, price DOUBLE PRECISION, symbol TEXT, pad TEXT"


def fixture_service(scenario, fixture_path, ready_path):
    lines = fixture_path.read_bytes().splitlines(keepends=True)
    if scenario == "http-poll":
        pages = iter(b"".join(lines[i : i + 128]) for i in range(0, len(lines), 128))

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                page = next(pages, b"")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)

        with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
            ready_path.write_text(f"http://127.0.0.1:{server.server_port}/data")
            server.serve_forever()
    else:
        from websockets.asyncio.server import serve

        async def run():
            sent = False

            async def handler(socket):
                nonlocal sent
                if not sent:
                    sent = True
                    for line in lines:
                        await socket.send(line.rstrip(b"\n").decode())
                await socket.wait_closed()

            async with serve(handler, "127.0.0.1", 0, compression=None) as server:
                port = server.sockets[0].getsockname()[1]
                ready_path.write_text(f"ws://127.0.0.1:{port}/data")
                await asyncio.Future()

        asyncio.run(run())


def parquet_fixture(fixture_path, directory):
    import pyarrow.json
    import pyarrow.parquet

    directory.mkdir()
    table = pyarrow.json.read_json(fixture_path)
    for index, offset in enumerate(range(0, table.num_rows, PARQUET_ROWS)):
        path = directory / f"input-{index:05}.parquet"
        pyarrow.parquet.write_table(
            table.slice(offset, PARQUET_ROWS), path, compression="snappy"
        )
    return directory


def arroyo_literal(value):
    return "'" + value.replace("'", "''") + "'"


def arroyo_query(scenario, endpoint, destination):
    if scenario.startswith("file-"):
        root = arroyo_literal(endpoint)
        options = (
            "connector = 'filesystem', type = 'source', format = 'parquet', "
            f"path = {root}"
        )
    else:
        connector = "polling_http" if scenario == "http-poll" else "websocket"
        options = (
            f"connector = '{connector}', endpoint = {arroyo_literal(endpoint)}, "
            "format = 'json'"
        )
        if scenario == "http-poll":
            options += ", poll_interval_ms = '50', framing = 'newline'"
    sink = "connector = 'stdout', format = 'json'"
    if destination is not None:
        target = arroyo_literal(str(destination))
        sink = (
            "connector = 'filesystem', format = 'parquet', type = 'sink', "
            f"path = {target}, 'rolling_policy.interval' = INTERVAL '1 second'"
        )
    # Arroyo options and sink values use SQL literals with escaped quotes.
    return f"""
CREATE TABLE input_data ({COLUMNS}) WITH ({options});
CREATE TABLE observed (id BIGINT) WITH ({sink});
INSERT INTO observed SELECT id FROM input_data;
"""  # nosec B608


def arroyo_adapter(binary, scenario, endpoint, rows):
    destination = None
    if scenario == "file-sink":
        destination = Path("committed").resolve()
        destination.mkdir()
    query = Path("source.sql")
    query.write_text(arroyo_query(scenario, endpoint, destination))
    with (
        Path("arroyo.stdout.log").open("w+") as log,
        # The operator-provided Arroyo binary receives a generated fixture SQL file.
        # nosemgrep: dangerous-subprocess-use-audit
        subprocess.Popen(  # nosec B603
            [
                binary,
                "-c",
                str(ASSETS / "kafka-steady-arroyo.toml"),
                "run",
                "--name",
                "connector-source-bench",
                "-p",
                "1",
                "-s",
                str(Path("state").resolve()),
                str(query),
            ],
            stdout=log,
            env=dict(os.environ, TOKIO_WORKER_THREADS="4"),
        ) as process,
        Path(log.name).open() as reader,
    ):
        try:
            if destination is not None:
                return wait_for_parquet(destination, rows, process)
            return observe_arroyo(process, reader, rows)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def observe_arroyo(process, reader, rows):
    count = 0
    complete_at = None
    while True:
        offset = reader.tell()
        line = reader.readline()
        if line.endswith("\n"):
            if print_arroyo_id(line):
                count += 1
                if count == rows:
                    complete_at = time.monotonic()
            continue
        reader.seek(offset)
        status = process.poll()
        if status is not None:
            return status
        if complete_at is not None and time.monotonic() - complete_at >= 1:
            return 0
        time.sleep(0.01)


def print_arroyo_id(line):
    try:
        row = json.loads(line)
    except ValueError:
        return False
    if not isinstance(row, dict) or "id" not in row:
        return False
    print(json.dumps({"id": row["id"]}), flush=True)
    return True


def published_parts(root):
    for path in sorted(root.rglob("*.parquet")):
        if not any(
            part.startswith((".", "__in_progress"))
            for part in path.relative_to(root).parts
        ):
            yield path


def emit_parquet(root):
    import pyarrow.parquet

    for path in published_parts(root):
        for batch in pyarrow.parquet.ParquetFile(path).iter_batches(columns=["id"]):
            for row_id in batch[0].to_pylist():
                print(json.dumps({"id": row_id}))
    sys.stdout.flush()


def wait_for_risingwave_ports():
    # single_node fixes its internal ports even when the SQL listener is dynamic.
    deadline = time.monotonic() + 60
    while True:
        try:
            for port in (5688, 5690, 5691, 6660):
                with socket.socket() as listener:
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    listener.bind(("127.0.0.1", port))
            return
        except OSError as error:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"RisingWave internal port {port} unavailable: {error}"
                ) from error
            time.sleep(0.25)


def wait_for_compute(connection):
    import psycopg

    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            (count,) = connection.execute(
                "SELECT count(*) FROM rw_catalog.rw_worker_nodes "
                "WHERE is_streaming AND state = 'RUNNING'"
            ).fetchone()
            if count:
                return
        except psycopg.Error:
            pass
        time.sleep(0.1)
    raise RuntimeError("RisingWave streaming worker did not become ready")


def risingwave_adapter(binary, scenario, endpoint, rows):
    import psycopg

    config = Path("risingwave.toml")
    config.write_text(
        (ASSETS / "kafka-steady-risingwave.toml").read_text()
        + "\n[frontend]\nunsafe_enable_local_fs_connector = true\n"
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # The operator-provided RisingWave binary receives loopback fixture options.
    # nosemgrep: dangerous-subprocess-use-audit
    with subprocess.Popen(  # nosec B603
        [
            binary,
            "single_node",
            "--config-path",
            str(config),
            "--store-directory",
            "state",
            "--listen-addr",
            f"127.0.0.1:{port}",
            "--parallelism",
            "1",
            "--total-memory-bytes",
            str(8 << 30),
            "--compaction-worker-threads-number",
            "1",
        ],
        stdout=sys.stderr,
        env=dict(os.environ, RUST_LOG="warn", RW_TELEMETRY_ENABLED="false"),
    ) as process:
        try:
            while process.poll() is None:
                try:
                    connection = psycopg.connect(
                        host="127.0.0.1",
                        port=port,
                        user="root",
                        dbname="dev",
                        autocommit=True,
                        connect_timeout=1,
                    )
                except psycopg.OperationalError:
                    time.sleep(0.1)
                else:
                    break
            else:
                raise RuntimeError(
                    f"RisingWave exited with status {process.returncode}"
                )

            with connection:
                return observe_risingwave(connection, scenario, endpoint, rows)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def observe_risingwave(connection, scenario, endpoint, rows):
    from psycopg import sql

    wait_for_compute(connection)
    connection.execute("SET streaming_parallelism = 1")
    kind = "TABLE" if scenario == "file-source" else "SOURCE"
    # DDL grammar is fixed and the fixture path is a psycopg Literal.
    # nosemgrep: sqlalchemy-execute-raw-query
    connection.execute(
        sql.SQL("""
CREATE {} input_data ({}) WITH (
    connector = 'posix_fs', posix_fs.root = {}, match_pattern = '*.parquet'
) FORMAT PLAIN ENCODE PARQUET
""").format(sql.SQL(kind), sql.SQL(COLUMNS), sql.Literal(endpoint))
    )
    if scenario == "clickhouse-sink":
        destination = os.environ["CONNECTOR_CLICKHOUSE_URL"]
        # The DDL template is fixed and psycopg quotes the ClickHouse URL as a literal.
        # nosemgrep: sqlalchemy-execute-raw-query
        connection.execute(
            sql.SQL("""
CREATE SINK observed AS SELECT id FROM input_data WITH (
    connector = 'clickhouse', type = 'append-only', clickhouse.url = {},
    clickhouse.user = 'default', clickhouse.password = '',
    clickhouse.database = 'default', clickhouse.table = 'observed',
    commit_checkpoint_interval = 1
)
""").format(sql.Literal(destination))
        )
        clickhouse.observe(destination, rows)
        return 0
    if scenario == "file-sink":
        destination = Path("committed").resolve()
        destination.mkdir()
        # The DDL template is fixed and psycopg quotes the output path as a literal.
        # nosemgrep: sqlalchemy-execute-raw-query
        connection.execute(
            sql.SQL("""
CREATE SINK observed AS SELECT id FROM input_data WITH (
    connector = 'fs', type = 'append-only', fs.path = {},
    max_row_count = 1
) FORMAT PLAIN ENCODE PARQUET (force_append_only = true)
""").format(sql.Literal(str(destination)))
        )
        return wait_for_parquet(destination, rows)
    while True:
        count = connection.execute("SELECT count(*) FROM input_data").fetchone()[0]
        if count >= rows:
            break
        time.sleep(0.1)
    for (row_id,) in connection.execute("SELECT id FROM input_data"):
        print(json.dumps({"id": row_id}))
    sys.stdout.flush()
    return 0


def wait_for_parquet(root, rows, process=None):
    import pyarrow
    import pyarrow.parquet

    while True:
        total = 0
        for path in published_parts(root):
            try:
                total += pyarrow.parquet.ParquetFile(path).metadata.num_rows
            except (pyarrow.ArrowInvalid, FileNotFoundError):
                continue
        if total >= rows:
            emit_parquet(root)
            return 0
        if process is not None and process.poll() is not None:
            return process.returncode
        time.sleep(0.1)


@contextlib.contextmanager
def endpoint_for(args, fixture_path, directory, parquet):
    if parquet:
        yield str(parquet)
        return
    ready = directory / "endpoint"
    with (
        (directory / "fixture.log").open("w") as log,
        # Resolved taskset launches the fixed fixture service with argv and no shell.
        # nosemgrep: dangerous-subprocess-use-audit
        subprocess.Popen(  # nosec B603
            # The fixed script receives a validated scenario and generated paths.
            # nosemgrep: dangerous-subprocess-use-tainted-env-args
            [
                external.executable("taskset"),
                "-c",
                args.broker_cpu,
                sys.executable,
                __file__,
                "serve",
                args.scenario,
                str(fixture_path),
                str(ready),
            ],
            stderr=log,
        ) as process,
    ):
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and process.poll() is None:
                if ready.exists() and (address := ready.read_text()):
                    yield address
                    return
                time.sleep(0.02)
            raise RuntimeError(f"fixture failed to start; see {log.name}")
        finally:
            process.terminate()
            process.wait(5)


def engine_paths(engines, scenario):
    variables = {
        "calcflow": "CALC_FLOW_LOCAL_BENCH_BIN",
        "arroyo": "ARROYO_BIN",
        "risingwave": "RW_BIN",
    }
    return {
        engine: str(Path(os.environ[variables[engine]]).resolve(strict=True))
        for engine in engines
        if scenario[engine]
    }


def verify_engine_versions(paths, versions):
    for engine in paths.keys() - {"calcflow"}:
        # The resolved engine selected by the operator receives only --version.
        # nosemgrep: dangerous-subprocess-use-audit
        version = subprocess.check_output(  # nosec B603
            # The binary path is resolved from the explicit benchmark configuration.
            # nosemgrep: dangerous-subprocess-use-tainted-env-args
            [paths[engine], "--version"],
            text=True,
            timeout=10,
        ).strip()
        if versions[engine] not in version:
            raise ValueError(f"{engine} version mismatch: {version}")


class LocalFixture(NamedTuple):
    path: Path
    parquet: Path | None
    server_binary: str | None


class LocalEngines(NamedTuple):
    names: list[str]
    paths: dict[str, str]
    versions: dict[str, str]


def record_configuration(output, args, fixture, paths):
    # Resolved Git runs a fixed rev-parse command in the checkout.
    # nosemgrep: dangerous-subprocess-use-audit
    revision = subprocess.check_output(  # nosec B603
        [external.executable("git"), "-C", str(ASSETS), "rev-parse", "HEAD"], text=True
    ).strip()
    configuration = {
        "checkout": revision,
        "parameters": vars(args),
        "python_version": sys.version.split()[0],
        "sha256": {},
    }
    artifacts = {"fixture.ndjson": fixture.path}
    if fixture.parquet:
        artifacts.update(
            {path.name: path for path in sorted(fixture.parquet.glob("*.parquet"))}
        )
    artifacts.update({engine: Path(path) for engine, path in paths.items()})
    if fixture.server_binary:
        artifacts["clickhouse"] = Path(fixture.server_binary)
    for name, path in artifacts.items():
        with path.open("rb") as binary:
            configuration["sha256"][name] = hashlib.file_digest(
                binary, "sha256"
            ).hexdigest()
    (output / "configuration.json").write_text(
        json.dumps(configuration, default=str, indent=2) + "\n"
    )
    return revision


def engine_command(binary, engine, args, endpoint, parquet):
    command = [binary, args.scenario, endpoint, str(args.rows)]
    if engine != "calcflow" or (args.scenario != "file-source" and parquet):
        return [sys.executable, __file__, engine, *command]
    return command


def measure_engine(args, directory, fixture, engine, binary):
    directory.mkdir()
    try:
        if engine == "risingwave":
            wait_for_risingwave_ports()
        with contextlib.ExitStack() as stack:
            endpoint = stack.enter_context(
                endpoint_for(args, fixture.path, directory, fixture.parquet)
            )
            env = dict(os.environ, TOKIO_WORKER_THREADS="4")
            if fixture.server_binary:
                env["CONNECTOR_CLICKHOUSE_URL"] = stack.enter_context(
                    clickhouse.server(fixture.server_binary, directory, args.broker_cpu)
                )
            command = engine_command(binary, engine, args, endpoint, fixture.parquet)
            return external.measure(
                directory,
                {"run": command},
                env,
                external.MeasurementLimits(args.rows, args.engine_cpu, args.timeout),
            )
    except (
        RuntimeError,
        ValueError,
        KeyError,
        OSError,
        subprocess.SubprocessError,
    ) as error:
        return {"status": "failed", "reason": str(error)}


def result_details(args, engine, version, fixture):
    if fixture.server_binary:
        transport = "JSONEachRow" if engine == "calcflow" else "RowBinary"
        encoding = f"Parquet/Snappy input; {transport} inserts"
        durability = "ClickHouse MergeTree; server " + clickhouse.VERSION
    else:
        encoding = "Parquet/Snappy" if fixture.parquet else "256-byte JSON records"
        if args.scenario == "file-sink":
            durability = "published Parquet parts"
        elif engine == "risingwave":
            durability = "Hummock table plus SQL extraction"
        else:
            durability = "stdout ID observation"
    return {
        "version": version,
        "encoding": encoding,
        "durability": durability,
        "delivery": "finite completeness check; no recovery guarantee",
        "engine_cpu": args.engine_cpu,
        "fixture_cpu": args.broker_cpu,
        "observer_cpu": args.observer_cpu,
        "rows": args.rows,
    }


def measure_engines(args, output, scenario, fixture, selected):
    results = []
    for engine in selected.names:
        if engine in selected.paths:
            result = measure_engine(
                args,
                output / engine,
                fixture,
                engine,
                selected.paths[engine],
            )
            result.update(
                result_details(args, engine, selected.versions[engine], fixture)
            )
        elif scenario[engine]:
            result = {"status": "blocked", "reason": scenario["blocker"]}
        else:
            result = {"status": "unsupported", "reason": "No matching connector"}
        results.append(dict(result, scenario=args.scenario, engine=engine))
        external.write_results(output, results)
    return external.exit_status(results)


def run(args, output, engines, matrix, budgets):
    scenario = matrix["scenarios"][args.scenario]
    versions = matrix["versions"]
    if set.union(*budgets) - os.sched_getaffinity(0) or len(set.union(*budgets)) != sum(
        map(len, budgets)
    ):
        raise ValueError("CPU budgets must be available and disjoint")
    paths = engine_paths(engines, scenario)
    verify_engine_versions(paths, versions)
    database = args.scenario == "clickhouse-sink"
    server_binary = (
        str(Path(os.environ["CLICKHOUSE_BIN"]).resolve(strict=True))
        if database
        else None
    )
    fixture_path = output / "fixture.ndjson"
    external.fixture(fixture_path, args.rows)
    parquet = (
        parquet_fixture(fixture_path, output / "parquet")
        if args.scenario.startswith("file-") or database
        else None
    )
    fixture = LocalFixture(fixture_path, parquet, server_binary)
    revision = record_configuration(output, args, fixture, paths)
    selected = LocalEngines(engines, paths, {**versions, "calcflow": revision})
    original = os.sched_getaffinity(0)
    os.sched_setaffinity(0, budgets[2])
    try:
        return measure_engines(args, output, scenario, fixture, selected)
    finally:
        os.sched_setaffinity(0, original)


if __name__ == "__main__":
    action, *arguments = sys.argv[1:]
    if action == "serve":
        scenario, fixture_path, ready_path = arguments
        fixture_service(scenario, Path(fixture_path), Path(ready_path))
    elif action == "arroyo":
        binary, scenario, endpoint, rows = arguments
        sys.exit(arroyo_adapter(binary, scenario, endpoint, int(rows)))
    elif action == "risingwave":
        binary, scenario, endpoint, rows = arguments
        sys.exit(risingwave_adapter(binary, scenario, endpoint, int(rows)))
    elif action == "calcflow":
        # The internal adapter passes the resolved binary and fixture values as argv.
        # nosemgrep: dangerous-subprocess-use-audit
        subprocess.run(arguments, check=True)  # nosec B603
        if arguments[1] == "clickhouse-sink":
            clickhouse.observe(
                os.environ["CONNECTOR_CLICKHOUSE_URL"], int(arguments[3])
            )
        else:
            emit_parquet(Path("committed"))
