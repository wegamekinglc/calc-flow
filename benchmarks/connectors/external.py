"""Common finite-fixture timing and ID oracle for externally provisioned adapters."""

from __future__ import annotations

import contextlib
import csv
import json
import os
import shutil
import signal

# Local fixture process management uses argv and the launcher contract.
import subprocess  # nosec B404
import time
from pathlib import Path
from typing import NamedTuple

import psutil

FIRST_ID = 100_000_000_000
POLL_INTERVAL_SECONDS = 0.05


def executable(name):
    path = shutil.which(name)
    if path is None:
        raise FileNotFoundError(f"required benchmark executable not found: {name}")
    return str(Path(path).resolve())


def fixture(path, rows):
    with path.open("wb") as stream:
        for row_id in range(FIRST_ID, FIRST_ID + rows):
            prefix = (
                f'{{"id":{row_id},"ts":1730000000000,"price":12.5,"symbol":"TEST","pad":"'
            ).encode()
            stream.write(prefix + b"x" * (254 - len(prefix)) + b'"}\n')


def usage(process):
    cpu = 0.0
    rss = 0
    for child in [process, *process.children(recursive=True)]:
        try:
            clock = child.cpu_times()
            cpu += clock.user + clock.system
            rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return cpu, rss


def group_exists(process):
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return False
    return True


@contextlib.contextmanager
def process_group(command, **options):
    # Commands come from trusted local adapter config or built-in argv lists.
    # nosemgrep: dangerous-subprocess-use-audit
    with subprocess.Popen(command, start_new_session=True, **options) as process:  # nosec B603
        try:
            yield process
        finally:
            if group_exists(process):
                # The leader may already have exited while children still run.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(5)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(5)


def prepare(directory, specification, env, prefix, timeout):
    with (directory / "prepare.log").open("w") as prepare_log:
        if specification.get("prepare"):
            command = prefix + specification["prepare"]
            with process_group(
                command,
                cwd=directory,
                env=env,
                stdout=prepare_log,
                stderr=subprocess.STDOUT,
            ) as process:
                exit_code = process.wait(timeout)
                if group_exists(process):
                    raise ValueError("prepare exited with a remaining process group")
                if exit_code:
                    raise subprocess.CalledProcessError(exit_code, command)


def complete_lines(observer, exited):
    while True:
        offset = observer.tell()
        line = observer.readline()
        if line.endswith("\n"):
            yield line
            continue
        if line and exited:
            raise ValueError("adapter output ends with an incomplete ID record")
        observer.seek(offset)
        return


class AcceptedIds:
    def __init__(self, rows, started):
        self.rows = rows
        self.seen = bytearray(rows)
        self.started = started
        self.count = 0
        self.first = None
        self.finished = None

    def accept(self, line):
        row_id = json.loads(line)["id"]
        if type(row_id) is not int or not FIRST_ID <= row_id < FIRST_ID + len(
            self.seen
        ):
            raise ValueError(f"unexpected ID {row_id!r}")
        index = row_id - FIRST_ID
        if self.seen[index]:
            raise ValueError(f"duplicate ID {row_id}")
        self.seen[index] = 1
        self.count += 1
        if self.count == 1 or self.count == len(self.seen):
            verified_at = time.monotonic() - self.started
            if self.count == 1:
                self.first = verified_at
            if self.count == len(self.seen):
                self.finished = verified_at


def exit_result(exit_code, count, rows):
    if exit_code:
        return "failed", f"adapter exited with status {exit_code}"
    if count == rows:
        return "passed", None
    return "incomplete", "adapter exited before all expected IDs were visible"


def sample_usage(tracked, writer, started):
    try:
        cpu, rss = usage(tracked)
    except psutil.NoSuchProcess:
        return 0.0, 0
    writer.writerow((time.monotonic() - started, cpu, rss))
    return cpu, rss


def observe(process, observer, writer, accepted, timeout):
    started = accepted.started
    tracked = psutil.Process(process.pid)
    peak = 0
    cpu = 0.0
    while True:
        exit_code = process.poll()
        if exit_code is not None and group_exists(process):
            status, reason = "failed", "adapter exited with a remaining process group"
            break
        if exit_code is None:
            used_cpu, rss = sample_usage(tracked, writer, started)
            cpu, peak = max(cpu, used_cpu), max(peak, rss)
        for line in complete_lines(observer, exit_code is not None):
            accepted.accept(line)
        if exit_code is not None:
            status, reason = exit_result(exit_code, accepted.count, accepted.rows)
            break
        if time.monotonic() - started >= timeout:
            status, reason = (
                "incomplete",
                f"observation timed out after {timeout} seconds",
            )
            break
        time.sleep(POLL_INTERVAL_SECONDS)
    return observation_result(accepted, status, reason, cpu, peak)


def observation_result(accepted, status, reason, cpu, peak):
    return {
        "status": status,
        "reason": reason,
        "poll_interval_seconds": POLL_INTERVAL_SECONDS,
        "verified_unique": accepted.count,
        "first_visible_seconds": accepted.first,
        "drain_seconds": accepted.finished,
        "rows_s": accepted.count / accepted.finished if status == "passed" else None,
        "process_cpu_seconds_sampled": cpu,
        "engine_peak_rss_bytes": peak,
    }


class MeasurementLimits(NamedTuple):
    rows: int
    cpus: str
    timeout: float


def measure(directory, specification, env, limits):
    rows, cpus, timeout = limits
    prefix = [executable("taskset"), "-c", cpus]
    prepare(directory, specification, env, prefix, timeout)
    with (
        (directory / "ids.ndjson").open("w+") as ids,
        (directory / "engine.log").open("w") as log,
        (directory / "usage.csv").open("w") as metrics,
    ):
        writer = csv.writer(metrics)
        writer.writerow(("elapsed_seconds", "cpu_seconds", "rss_bytes"))
        started = time.monotonic()
        with (
            process_group(
                prefix + specification["run"],
                cwd=directory,
                env=env,
                stdout=ids,
                stderr=log,
            ) as process,
            (directory / "ids.ndjson").open() as observer,
        ):
            return observe(
                process, observer, writer, AcceptedIds(rows, started), timeout
            )


def run_adapter(args, directory, spec, fixture_path):
    directory.mkdir()
    env = dict(
        os.environ,
        CONNECTOR_FIXTURE=str(fixture_path),
        CONNECTOR_ROWS=str(args.rows),
        CONNECTOR_WORKDIR=str(directory),
    )
    details = {
        key: spec[key]
        for key in (
            "version",
            "encoding",
            "durability",
            "delivery",
            "resource_boundary",
        )
    }
    try:
        result = measure(
            directory,
            spec,
            env,
            MeasurementLimits(args.rows, args.engine_cpu, args.timeout),
        )
    except (ValueError, KeyError, subprocess.SubprocessError, OSError) as error:
        result = {"status": "failed", "reason": str(error)}
    return {**result, **details}


def run(args, output, engines, scenario):
    configuration = json.loads(args.adapters.read_text())
    if configuration["scenario"] != args.scenario:
        raise ValueError("adapter scenario differs from the selected scenario")
    specs = configuration["engines"]
    fixture_path = output / "fixture.ndjson"
    fixture(fixture_path, args.rows)
    results = []
    for engine in engines:
        spec = specs.get(engine)
        if not scenario[engine]:
            result = {"status": "unsupported", "reason": "No matching connector"}
        elif spec is None:
            result = {"status": "blocked", "reason": scenario["blocker"]}
        else:
            result = run_adapter(args, output / engine, spec, fixture_path)
        results.append(dict(result, scenario=args.scenario, engine=engine))
        write_results(output, results)
    return exit_status(results)


def write_results(output, results):
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = [
        "| Engine | Status | Unique ID/s | First visible (s) | Drain (s) |"
        " CPU (s) | RSS (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        data = [
            result.get(field)
            for field in (
                "rows_s",
                "first_visible_seconds",
                "drain_seconds",
                "process_cpu_seconds_sampled",
            )
        ]
        peak = result.get("engine_peak_rss_bytes")
        data.append(peak / 2**20 if peak is not None else None)
        cells = " | ".join(
            f"{value:.2f}" if value is not None else "—" for value in data
        )
        lines.append(f"| {result['engine']} | {result['status']} | {cells} |")
    (output / "results.md").write_text("\n".join(lines) + "\n")


def exit_status(results):
    comparable = [result for result in results if result["status"] != "unsupported"]
    return (
        0
        if comparable and all(result["status"] == "passed" for result in comparable)
        else 2
    )
