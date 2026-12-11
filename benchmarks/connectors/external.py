"""Common finite-fixture timing and ID oracle for externally provisioned adapters."""

from __future__ import annotations

import contextlib
import csv
import json
import os
import signal
import subprocess
import time

import psutil

FIRST_ID = 100_000_000_000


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


def measure(directory, specification, env, rows, cpus, timeout):
    seen = bytearray(rows)
    count = 0
    first = None
    finished = None
    peak = 0
    cpu = 0.0
    status = "incomplete"
    reason = None
    prefix = ["taskset", "-c", cpus]
    with (directory / "prepare.log").open("w") as prepare_log:
        if specification.get("prepare"):
            subprocess.run(
                prefix + specification["prepare"],
                cwd=directory,
                env=env,
                stdout=prepare_log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=timeout,
            )
    with (
        (directory / "ids.ndjson").open("w+") as ids,
        (directory / "engine.log").open("w") as log,
        (directory / "usage.csv").open("w") as metrics,
    ):
        writer = csv.writer(metrics)
        writer.writerow(("elapsed_seconds", "cpu_seconds", "rss_bytes"))
        started = time.monotonic()
        with (
            subprocess.Popen(
                prefix + specification["run"],
                cwd=directory,
                env=env,
                stdout=ids,
                stderr=log,
                start_new_session=True,
            ) as process,
            (directory / "ids.ndjson").open() as observer,
        ):
            tracked = psutil.Process(process.pid)
            try:
                while True:
                    elapsed = time.monotonic() - started
                    exit_code = process.poll()
                    if exit_code is None:
                        try:
                            usage_cpu, rss = usage(tracked)
                            cpu, peak = max(cpu, usage_cpu), max(peak, rss)
                            writer.writerow((elapsed, usage_cpu, rss))
                        except psutil.NoSuchProcess:
                            pass
                    while True:
                        offset = observer.tell()
                        line = observer.readline()
                        if not line.endswith("\n"):
                            observer.seek(offset)
                            break
                        row_id = json.loads(line)["id"]
                        if (
                            type(row_id) is not int
                            or not FIRST_ID <= row_id < FIRST_ID + rows
                        ):
                            raise ValueError(f"unexpected ID {row_id!r}")
                        index = row_id - FIRST_ID
                        if seen[index]:
                            raise ValueError(f"duplicate ID {row_id}")
                        seen[index] = 1
                        count += 1
                        first = elapsed if first is None else first
                        if count == rows:
                            finished = elapsed
                    if exit_code is not None:
                        if exit_code == 0 and count == rows:
                            status = "passed"
                        elif exit_code:
                            status = "failed"
                            reason = f"adapter exited with status {exit_code}"
                        else:
                            reason = (
                                "adapter exited before all expected IDs were visible"
                            )
                        break
                    if elapsed >= timeout:
                        reason = f"observation timed out after {timeout} seconds"
                        break
                    time.sleep(0.05)
            finally:
                if process.poll() is None:
                    # Only signal the process group created by this invocation.
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(5)
                    # A wrapper can exit while its child still handles SIGTERM.
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(5)
    return {
        "status": status,
        "reason": reason,
        "verified_unique": count,
        "first_visible_seconds": first,
        "drain_seconds": finished,
        "rows_s": rows / finished if status == "passed" else None,
        "process_cpu_seconds_sampled": cpu,
        "engine_peak_rss_bytes": peak,
    }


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
        if not scenario[engine] or spec is None:
            result = {
                "status": "blocked" if scenario[engine] else "unsupported",
                "reason": scenario["blocker"]
                if scenario[engine]
                else "No matching connector",
            }
        else:
            directory = output / engine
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
                    directory, spec, env, args.rows, args.engine_cpu, args.timeout
                )
            except (ValueError, KeyError, subprocess.SubprocessError, OSError) as error:
                result = {"status": "failed", "reason": str(error)}
            result.update(details)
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
