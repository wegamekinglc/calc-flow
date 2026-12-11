import csv
import json
import os
import re
import signal

# Local fixture process management uses argv and the launcher contract.
import subprocess  # nosec B404
import threading
import time
import traceback
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import NamedTuple

import psutil
import psycopg
from confluent_kafka import IsolationLevel, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic, OffsetSpec
from external import executable
from psycopg import sql

ROOT = Path(os.environ["COMPARE_ROOT"])
START = Path.cwd()
ASSETS = Path(__file__).resolve().parent
BINARY = str(Path(os.environ["CALC_FLOW_BENCH_BIN"]).resolve())
DEADLINE = int(os.environ["CONNECTOR_TIMEOUT"])
RW_PORT = int(os.environ.get("RW_PORT", "14566"))
BROKER = os.environ["CALC_FLOW_KAFKA_BOOTSTRAP"]
ENGINE_CPU = os.environ["ENGINE_CPU"]
WATCH_CPU = os.environ["WATCH_CPU"]
TASKSET = executable(os.environ.get("CONNECTOR_TASKSET_BIN") or "taskset")
DAEMON = int(os.environ.get("DAEMON_PID") or 0)


def start(stack, name, command, env=None):
    handle = stack.enter_context((START / f"kafka-final-{name}.log").open("w"))
    print(name, command, flush=True)
    # Only benchmark-built argv lists reach this local lifecycle helper.
    # nosemgrep: dangerous-subprocess-use-audit
    return subprocess.Popen(  # nosec B603
        # The launch environment is built from the local benchmark configuration.
        # nosemgrep: dangerous-subprocess-use-tainted-env-args
        command,
        stdout=handle,
        stderr=handle,
        env=env,
        cwd=ROOT,
        start_new_session=True,
    )


def signal_children(children, send):
    for child in children:
        if child.pid != DAEMON and child.is_running():
            with suppress(psutil.NoSuchProcess):
                send(child)


def stop_children(children):
    signal_children(children, psutil.Process.terminate)
    _, remaining = psutil.wait_procs(children, timeout=2)
    signal_children(remaining, psutil.Process.kill)


def process_children(pid):
    try:
        return [
            child
            for child in psutil.Process(pid).children(recursive=True)
            if child.pid != DAEMON
        ]
    except psutil.NoSuchProcess:
        return []


def stop(process, gentle=signal.SIGTERM, seconds=30):
    if process is None:
        return
    if process.pid == DAEMON:
        raise RuntimeError("refusing to stop the workspace daemon")
    children = process_children(process.pid)
    if process.poll() is None:
        process.send_signal(signal.SIGCONT)
        process.send_signal(gentle)
    try:
        process.wait(seconds)
    except subprocess.TimeoutExpired:
        if process.poll() is None:
            process.kill()
        process.wait(5)
    stop_children(children)


def get_usage(pid, children=True):
    try:
        process = psutil.Process(pid)
        procs = [process, *(process.children(recursive=True) if children else [])]
    except psutil.NoSuchProcess:
        return 0, 0
    cpu, rss = 0, 0
    for proc in procs:
        try:
            clocks = proc.cpu_times()
            cpu += clocks.user + clocks.system
            rss += proc.memory_info().rss
        except (psutil.NoSuchProcess, ProcessLookupError, IndexError):
            pass
    return round(cpu, 3), rss


def create_topic(admin, name, partitions, config=None):
    future = admin.create_topics(
        [NewTopic(name, partitions, 1, config=config or {})], request_timeout=12
    )
    future[name].result(12)


def watermarks(admin, topic, partitions, isolation=IsolationLevel.READ_UNCOMMITTED):
    futures = admin.list_offsets(
        {TopicPartition(topic, p): OffsetSpec.latest() for p in range(partitions)},
        isolation_level=isolation,
        request_timeout=4,
    )
    return [future.result(4).offset for future in futures.values()]


def prefill(admin, topic, total):
    if total <= 0 or total % 24:
        raise ValueError("prefill rows must be a positive multiple of 24")
    create_topic(admin, topic, 24)
    env = dict(
        os.environ,
        PROBE_TOPIC=topic,
        FIRST_OFFSET="0",
        MAX_ROUNDS=str(total // 24),
        PRODUCER_SECS="500",
    )
    env.pop("PRODUCER_PACE", None)
    with ExitStack() as stack:
        proc = start(
            stack,
            topic + "-produce",
            [TASKSET, "-c", WATCH_CPU, BINARY, "produce"],
            env,
        )
        try:
            exit_code = proc.wait(515)
            if exit_code:
                raise RuntimeError(f"Kafka prefill exited with status {exit_code}")
        finally:
            if proc.poll() is None:
                stop(proc)
    verify_prefill(admin, topic, total)


def verify_prefill(admin, topic, total):
    match = re.search(
        r"produce_final,([^,]+),(\d+)",
        (START / f"kafka-final-{topic}-produce.log").read_text(),
    )
    if match is None or int(match[2]) != total:
        raise RuntimeError(f"Kafka prefill did not report {total} rows")
    if watermarks(admin, topic, 24) != [total // 24] * 24:
        raise RuntimeError("Kafka prefill partition watermarks differ from the fixture")
    print(topic, "prefill", match[1], total, flush=True)


def make_engine(stack, engine, topic, output, engine_stop):
    run = engine
    env = os.environ.copy()
    env.pop("DAL621_TXN_FAULT", None)
    env.update(RUST_LOG="info", TOKIO_WORKER_THREADS="4")
    prefix = [TASKSET, "-c", ENGINE_CPU]
    if engine == "calcflow":
        env.update(
            PROBE_TOPIC=topic,
            PROBE_OUTPUT=output,
            CHECKPOINT_ROOT=str(ROOT / f"{run}-state"),
            STOP_FILE=str(engine_stop),
            EPOCH_ROWS="8000000",
        )
        return start(stack, run, prefix + [BINARY, "run"], env)
    if engine == "arroyo":
        query = ROOT / f"{run}.sql"
        query.write_text(render_sql(engine, topic, output))
        return start(
            stack,
            run,
            prefix
            + [
                env["ARROYO_BIN"],
                "-c",
                str(ASSETS / "kafka-steady-arroyo.toml"),
                "run",
                "--name",
                run,
                "-p",
                "4",
                "-s",
                str(ROOT / f"{run}-state"),
                str(query),
            ],
            env,
        )
    env.update(RUST_LOG="warn", RW_TELEMETRY_ENABLED="false")
    return start(
        stack,
        run,
        prefix
        + [
            env["RW_BIN"],
            "single_node",
            "--config-path",
            str(ASSETS / "kafka-steady-risingwave.toml"),
            "--store-directory",
            str(ROOT / f"{run}-state"),
            "--listen-addr",
            f"127.0.0.1:{RW_PORT}",
            "--parallelism",
            "4",
            "--total-memory-bytes",
            str(8 << 30),
            "--compaction-worker-threads-number",
            "1",
        ],
        env,
    )


def render_sql(engine, topic, output):
    if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in (topic, output)):
        raise ValueError("invalid Kafka fixture topic")
    return (
        (ASSETS / f"kafka-steady-{engine}.sql")
        .read_text()
        .replace("compare-input", topic)
        .replace("compare-arroyo", output)
        .replace("compare-risingwave", output)
    )


def rw_connect():
    return psycopg.connect(
        host="127.0.0.1",
        port=RW_PORT,
        user="root",
        dbname="dev",
        connect_timeout=1,
        autocommit=True,
    )


def configure_rw(proc, topic, output, errors):
    try:
        deadline = time.monotonic() + min(DEADLINE, 30)
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                connection = rw_connect()
            except psycopg.OperationalError:
                time.sleep(0.25)
            else:
                with connection:
                    # The timeout is a fixture integer rendered through psycopg Literal.
                    # nosemgrep: sqlalchemy-execute-raw-query
                    connection.execute(
                        sql.SQL("SET statement_timeout = {}").format(
                            sql.Literal(f"{DEADLINE}s")
                        )
                    )
                    connection.execute("SET streaming_parallelism = 4")
                    for statement in render_sql("risingwave", topic, output).split(";"):
                        if statement.strip():
                            connection.execute(statement)
                    connection.execute("FLUSH")
                return
        raise TimeoutError("RisingWave SQL listener did not become ready")
    except Exception as error:
        errors.append(repr(error))


def risingwave_checkpoint():
    try:
        with rw_connect() as connection:
            connection.execute("SET statement_timeout = '1s'")
            return connection.execute(
                "SELECT MAX(version_id) FROM rw_catalog.rw_hummock_current_version"
            ).fetchone()[0]
    except psycopg.Error:
        return None


def checkpoint_token(run, engine):
    if engine == "risingwave":
        return risingwave_checkpoint()
    lines = (START / f"kafka-final-{run}.log").read_text().splitlines()
    if engine == "arroyo":
        epochs = [
            int(x)
            for line in lines
            for x in re.findall(
                r"Finished (?:committing )?checkpointing.* epoch=(\d+)", line
            )
        ]
        return max(epochs) if epochs else None
    return calcflow_checkpoint(lines)


def calcflow_checkpoint(lines):
    for line in reversed(lines):
        if line.startswith("steady_status,"):
            try:
                epochs = json.loads(line.split(",", 1)[1])["epochs"]
            except json.JSONDecodeError:
                continue
            return min(epochs) if all(epoch is not None for epoch in epochs) else None
    return None


def last_row_after_stop(path):
    for line in reversed(path.read_text().splitlines()):
        if line.startswith("verified_stop,"):
            return json.loads("[" + line.split(",", 1)[1] + "]")
    return None


def measure(admin, engine, topic, expected, duration=None):
    run = engine
    output = f"final-out-{run}"
    create_topic(admin, output, 4)
    if engine == "calcflow":
        create_topic(admin, output + "-ledger", 1, {"cleanup.policy": "compact"})
    result = dict(run=run, engine=engine, total_input=expected)
    stack = ExitStack()
    engine_stop = ROOT / f"{run}-stop"
    monitor_stop = ROOT / f"{run}-verify-stop"
    path = START / f"kafka-final-{run}-verify.log"
    verifier = proc = configurator = None
    errors = []
    try:
        verifier = start(
            stack,
            run + "-verify",
            [
                TASKSET,
                "-c",
                WATCH_CPU,
                BINARY,
                "verify",
                BROKER,
                output,
                str(expected),
                str(monitor_stop),
            ],
        )
        launched = time.time_ns()
        proc = make_engine(stack, engine, topic, output, engine_stop)
        if engine == "risingwave":
            configurator = threading.Thread(
                target=configure_rw, args=(proc, topic, output, errors)
            )
            configurator.start()
        result["launched_ns"] = launched
        observe_kafka(
            admin,
            stack,
            KafkaProcesses(proc, verifier, output, errors),
            path,
            KafkaObservation(result, expected, duration),
        )
    except Exception as error:
        result["error"] = repr(error)
        result["traceback"] = traceback.format_exc()
    finally:
        finish_engine(engine, proc, engine_stop, configurator, result)
        finish_verifier(verifier, monitor_stop, path, result)
        stack.close()
    return result


def finish_engine(engine, proc, engine_stop, configurator, result):
    engine_stop.touch()
    if engine == "calcflow" and proc is not None and proc.poll() is None:
        with suppress(subprocess.TimeoutExpired):
            proc.wait(12)
    stop(proc, signal.SIGINT if engine == "arroyo" else signal.SIGTERM)
    if configurator is not None:
        configurator.join(5)
    if proc is not None:
        result["engine_exit"] = proc.poll()


def finish_verifier(verifier, monitor_stop, path, result):
    if verifier is not None and verifier.poll() is None:
        time.sleep(3)
        monitor_stop.touch()
        try:
            verifier.wait(8)
        except subprocess.TimeoutExpired:
            stop(verifier)
    if path.exists():
        result["verified_stop"] = last_row_after_stop(path)
        if result["verified_stop"]:
            counts, offsets = result["verified_stop"]
            result["unique_beyond_contiguous_prefix"] = counts[0] - sum(offsets)


class KafkaObservation:
    def __init__(self, result, expected, duration):
        self.result = result
        self.expected = expected
        self.duration = duration
        self.launched = result["launched_ns"]
        self.first_visible = self.full = self.start_row = self.end_row = None
        self.token = self.checkpoint_observed_ns = None
        self.next_checkpoint = self.next_watermark = 0

    def update_checkpoint(self, now):
        if self.duration and now >= self.next_checkpoint:
            self.token = checkpoint_token(self.result["run"], self.result["engine"])
            if self.token and self.checkpoint_observed_ns is None:
                self.checkpoint_observed_ns = time.time_ns()
            self.next_checkpoint = now + 0.5

    def accept(self, row):
        if row[1] > 0 and self.first_visible is None:
            self.first_visible = row
            self.result["first_visible_seconds"] = (row[0] - self.launched) / 1e9
        if self.duration and self.token and row[1] > 0 and row[0] >= self.launched:
            self.record_window(row)
        if row[1] == self.expected:
            self.full = row

    def record_window(self, row):
        if self.start_row is None and row[0] >= self.checkpoint_observed_ns:
            self.start_row = row
            self.result["start_epoch"] = self.token
        elif (
            self.start_row
            and row[0] >= self.start_row[0] + self.duration * 1e9
            and self.end_row is None
        ):
            self.end_row = row
            self.result["end_epoch"] = self.token

    def sample(self, admin, processes, writer, watermark_file):
        now = time.monotonic()
        self.update_checkpoint(now)
        writer.writerow(
            (
                time.time_ns(),
                *get_usage(processes.engine.pid),
                *get_usage(int(os.environ["BROKER_PID"]), False),
                *get_usage(processes.verifier.pid),
                self.token,
            )
        )
        if self.duration and now >= self.next_watermark:
            record_watermarks(admin, processes.output, watermark_file)
            self.next_watermark = now + 2

    def finish(self, proc):
        result = self.result
        full, start_row, end_row = self.full, self.start_row, self.end_row
        launched, duration, expected = self.launched, self.duration, self.expected
        result["exit_before_stop"] = proc.poll()
        if full:
            seconds = (full[0] - launched) / 1e9
            result.update(
                drain_seconds=seconds,
                drain_rows_s=expected / seconds,
                full=full,
                first_ns=launched,
                last_ns=full[0],
            )
        if duration and start_row:
            result["window_start"] = start_row
        if end_row:
            seconds = (end_row[0] - start_row[0]) / 1e9
            unique = end_row[1] - start_row[1]
            result.update(
                window_end=end_row,
                seconds=seconds,
                unique=unique,
                rows_s=unique / seconds,
                records=end_row[3] - start_row[3],
                payload_bytes=end_row[4] - start_row[4],
                duplicates=end_row[2] - start_row[2],
                pending_end=expected - end_row[1],
                first_ns=start_row[0],
                last_ns=end_row[0],
            )


def record_watermarks(admin, output, stream):
    try:
        hw = watermarks(admin, output, 4)
        lso = watermarks(admin, output, 4, IsolationLevel.READ_COMMITTED)
        sample = {"hw": hw, "lso": lso}
    except Exception as error:
        sample = {"error": repr(error)}
    print(json.dumps({"wall_ns": time.time_ns(), **sample}), file=stream)


def verifier_rows(source):
    while True:
        position = source.tell()
        line = source.readline()
        if not line.endswith("\n"):
            source.seek(position)
            return
        if line.startswith("verified_stop,"):
            return
        row = list(map(int, line.rstrip().split(",")))
        if len(row) != 5:
            raise RuntimeError(f"unexpected verifier line {line!r}")
        yield row


def benchmark_running(deadline, proc, verifier):
    return (
        time.monotonic() < deadline and proc.poll() is None and verifier.poll() is None
    )


class KafkaProcesses(NamedTuple):
    engine: subprocess.Popen
    verifier: subprocess.Popen
    output: str
    errors: list[str]


def observe_kafka(admin, stack, processes, path, observation):
    run = observation.result["run"]
    acc = stack.enter_context((START / f"kafka-final-{run}-usage.csv").open("w"))
    writer = csv.writer(acc)
    writer.writerow(
        (
            "wall_ns",
            "engine_cpu_s",
            "engine_rss_bytes",
            "broker_cpu_s",
            "broker_rss_bytes",
            "verifier_cpu_s",
            "verifier_rss_bytes",
            "epoch",
        )
    )
    watermark_file = stack.enter_context(
        (START / f"kafka-final-{run}-watermarks.jsonl").open("w")
    )
    deadline = time.monotonic() + DEADLINE
    with path.open() as source:
        while benchmark_running(deadline, processes.engine, processes.verifier):
            if processes.errors:
                raise RuntimeError(processes.errors[0])
            observation.sample(admin, processes, writer, watermark_file)
            for row in verifier_rows(source):
                observation.accept(row)
                if observation.full:
                    break
            if observation.full or observation.end_row:
                break
            time.sleep(0.12)
    observation.finish(processes.engine)


def usage_summary(run, result):
    path = START / f"kafka-final-{run}-usage.csv"
    if not path.exists():
        return {}
    with path.open() as stream:
        samples = [
            row
            for row in csv.DictReader(stream)
            if result.get("first_ns", 0)
            <= int(row["wall_ns"])
            <= result.get("last_ns", float("inf"))
        ]
    if not samples:
        return {}
    elapsed = (int(samples[-1]["wall_ns"]) - int(samples[0]["wall_ns"])) / 1e9
    return {
        f"{component}_{metric}": value
        for component in ("engine", "broker", "verifier")
        for metric, value in component_usage(samples, component, elapsed).items()
    }


def component_usage(samples, component, elapsed):
    cpu_key = f"{component}_cpu_s"
    cpu_delta = float(samples[-1][cpu_key]) - float(samples[0][cpu_key])
    return {
        "peak_rss_bytes": max(int(row[f"{component}_rss_bytes"]) for row in samples),
        "cpu_cores": cpu_delta / elapsed if elapsed > 0 else None,
    }


def write_table(results):
    lines = [
        "| Engine | Status | Unique ID/s | First visible (s) | "
        "Drain (s) | CPU cores | Peak RSS (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:

        def display(value, decimals=2):
            return f"{value:,.{decimals}f}" if value is not None else "—"

        rate = row.get("rows_s", row.get("drain_rows_s"))
        rss = row.get("engine_peak_rss_bytes")
        lines.append(
            f"| {row['engine']} | {'passed' if row['passed'] else 'incomplete'} "
            f"| {display(rate, 0)} | {display(row.get('first_visible_seconds'))} "
            f"| {display(row.get('drain_seconds'))} "
            f"| {display(row.get('engine_cpu_cores'))} "
            f"| {display(rss / (1 << 20) if rss is not None else None)} |"
        )
    (START / "results.md").write_text("\n".join(lines) + "\n")


def observed_passed(result, window, total, counts, prefixes):
    if window:
        return (
            "seconds" in result
            and result["pending_end"] > 0
            and counts[1] == 0
            and sum(prefixes) == counts[0]
        )
    return (
        "drain_seconds" in result
        and counts[:2] == [total, 0]
        and prefixes == [total // 24] * 24
    )


def set_result_status(result, total, window, engine):
    counts, prefixes = result.get("verified_stop") or ([0, 0, 0, 0], [0] * 24)
    result.update(
        verified_unique=counts[0],
        verified_duplicates=counts[1],
        verified_prefixes=prefixes,
    )
    result["passed"] = (
        observed_passed(result, window, total, counts, prefixes)
        and "error" not in result
        and result.get("exit_before_stop") is None
        and (engine != "calcflow" or result.get("engine_exit") == 0)
    )


def run():
    admin = AdminClient({"bootstrap.servers": BROKER})
    total = int(os.environ["CONNECTOR_ROWS"])
    window = int(os.environ["CONNECTOR_WINDOW"])
    results = []
    prefill(admin, "connector-input", total)
    for engine in os.environ["CONNECTOR_ENGINES"].split(","):
        result = measure(admin, engine, "connector-input", total, window)
        set_result_status(result, total, window, engine)
        result["expected"] = total
        result.update(usage_summary(engine, result))
        results.append(result)
        write_table(results)
        (START / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return all(result["passed"] for result in results)


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        raise SystemExit(0 if run() else 1)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
