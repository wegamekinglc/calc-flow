"""Measure native JetStream delivery through durable checkpoints."""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import platform
import signal
import statistics
import subprocess  # nosec B404
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import NoReturn
from urllib.parse import urlsplit

from scripts.toolkit import (
    command_output,
    fingerprint_json,
    git_output,
    linear_percentile,
    require_executable,
    sha256_file,
    write_json,
)

ROOT = Path(__file__).resolve().parents[3]
PLAN = Path(__file__).with_name("plan.json")
SOURCES = (
    PLAN,
    Path(__file__),
    ROOT / "Cargo.lock",
    ROOT / "crates/calc-flow/src/config.rs",
    ROOT / "crates/calc-flow/src/continuous.rs",
    ROOT / "crates/calc-flow/src/connector/registry.rs",
    ROOT / "crates/calc-flow-connectors/src/jetstream.rs",
    ROOT / "crates/calc-flow-connectors/src/jetstream/source.rs",
    ROOT / "crates/calc-flow-connectors/examples/jetstream_source_benchmark.rs",
)


def isolated_environment() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("NATS_") and key != "token"
    }


def nats(cli: list[str], *command: str, payload: str = "") -> str:
    # The operator supplies the pinned local CLI. Commands receive fixed argv.
    result = subprocess.run(  # nosec B603  # nosemgrep
        [*cli, *command],  # nosemgrep: dangerous-subprocess-use-tainted-env-args
        text=True,
        input=payload,
        env=isolated_environment(),
        timeout=5,
        capture_output=True,
        shell=False,
        check=True,
    )
    return result.stdout


def publish_fixture(cli: list[str], stream: str, subject: str, plan: dict) -> list:
    expected = []
    for sequence in range(1, plan["messages"] + 1):
        base = (sequence - 1) * plan["rows_per_message"]
        ids = list(range(base, base + plan["rows_per_message"]))
        rows = "".join(f'{{"id":{value}}}\n' for value in ids)
        nats(cli, "pub", subject, "--jetstream", "--force-stdin", payload=rows)
        observed = json.loads(
            nats(cli, "stream", "get", stream, str(sequence), "--json")
        )
        decoded = base64.b64decode(observed["data"], validate=True)
        if observed["seq"] != sequence or decoded != rows.encode():
            raise ValueError("JetStream persisted a different fixture")
        expected.extend(ids)
    return expected


def measurement_plan(*, periodic: bool) -> dict:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    profile = plan.pop("periodic")
    return {**plan, **profile} if periodic else plan


def worker_call(arguments: list[str], folder: Path, timeout: int) -> dict:
    # Kill the isolated group so a taskset/time wrapper cannot outlive the run.
    with (
        (folder / "worker.json").open("w", encoding="utf-8") as output,
        (folder / "worker.log").open("w", encoding="utf-8") as error,
        subprocess.Popen(  # nosec B603  # nosemgrep
            arguments,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            cwd=ROOT,
            env=isolated_environment(),
            stdout=output,
            stderr=error,
            start_new_session=True,
            shell=False,
        ) as process,
    ):
        try:
            code = process.wait(timeout=timeout)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
    if code:
        raise RuntimeError(f"JetStream worker failed with exit code {code}: {folder}")
    return json.loads((folder / "worker.json").read_text(encoding="utf-8"))


def add_consumer(cli: list[str], stream: str, consumer: str) -> None:
    nats(
        cli,
        "consumer",
        "add",
        stream,
        consumer,
        "--pull",
        "--ack=explicit",
        "--deliver=all",
        "--max-pending=1",
        "--max-deliver=-1",
        "--wait=500ms",
        "--defaults",
    )


@dataclass(frozen=True)
class _StreamFixture:
    stream: str
    expected: list[int]
    messages: int
    interval_seconds: int | None


def sample(
    args: argparse.Namespace,
    cli: list[str],
    fixture: _StreamFixture,
    consumer: str,
    folder: Path,
) -> dict:
    folder.mkdir()
    add_consumer(cli, fixture.stream, consumer)
    output = folder / "rows.txt"
    usage = folder / "usage.csv"
    command = [
        require_executable("taskset"),
        "-c",
        args.cpu,
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage),
        str(args.binary),
        args.server,
        fixture.stream,
        consumer,
        str(folder / "managed"),
        str(fixture.messages),
        str(output),
    ]
    timeout = 20
    if fixture.interval_seconds is not None:
        command.extend(["--periodic-seconds", str(fixture.interval_seconds)])
        timeout += fixture.interval_seconds * 2
    started = time.monotonic()
    values = worker_call(command, folder, timeout)
    if values["checkpoints"] != fixture.messages:
        raise ValueError("the worker did not complete each checkpoint")
    wall_seconds = time.monotonic() - started
    actual = [int(row) for row in output.read_text(encoding="utf-8").splitlines()]
    observer = json.loads(
        nats(cli, "consumer", "info", fixture.stream, consumer, "--json")
    )
    write_json(folder / "observer.json", observer)
    verify_observation(actual, fixture.expected, observer, fixture.messages)
    user, system, rss = usage.read_text(encoding="utf-8").strip().split(",")
    return {
        **values,
        "wall_seconds": wall_seconds,
        "user_cpu_seconds": float(user),
        "system_cpu_seconds": float(system),
        "max_rss_kib": int(rss),
        "verified_rows": len(actual),
        "ack_floor": observer["ack_floor"]["stream_seq"],
        "values_sha256": fingerprint_json(actual),
        "rows_sha256": sha256_file(output),
        "argv": command,
    }


def verify_observation(
    actual: list, expected: list, observer: dict, messages: int
) -> None:
    if actual != expected:
        raise ValueError("delivered Arrow values differ from CLI readback")
    if observer["ack_floor"]["stream_seq"] != messages or observer["num_ack_pending"]:
        raise ValueError("JetStream CLI did not observe the durable ACK cut")


def provenance(args: argparse.Namespace) -> dict:
    return {
        "git_sha": git_output(ROOT, "rev-parse", "HEAD"),
        "git_tracked_status": git_output(ROOT, "status", "--porcelain", "-uno"),
        "binary_sha256": sha256_file(args.binary),
        "nats_sha256": sha256_file(args.nats),
        "nats_version": command_output([str(args.nats), "--version"], timeout=5),
        "rustc": command_output(["rustc", "--version", "--verbose"], timeout=5),
        "platform": platform.platform(),
        "cpu": args.cpu,
        "host_cpu": json.loads(command_output(["lscpu", "--json"], timeout=5)),
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in SOURCES
        },
    }


def measure_stream(
    args: argparse.Namespace, cli: list[str], stream: str, subject: str, plan: dict
) -> dict:
    nats(
        cli,
        "stream",
        "add",
        stream,
        f"--subjects={subject}",
        "--retention=limits",
        "--max-msg-size=65536",
        "--storage=file",
        "--replicas=1",
        "--defaults",
    )
    try:
        expected = publish_fixture(cli, stream, subject, plan)
        write_json(args.output / "fixture.json", expected)
        fixture = _StreamFixture(
            stream, expected, plan["messages"], plan.get("interval_seconds")
        )
        for index in range(plan["warmups"]):
            name = f"WARMUP_{index}"
            sample(args, cli, fixture, name, args.output / name)
        return {
            "samples": [
                sample(
                    args,
                    cli,
                    fixture,
                    f"SAMPLE_{index}",
                    args.output / f"SAMPLE_{index}",
                )
                for index in range(plan["samples"])
            ]
        }
    finally:
        nats(cli, "stream", "rm", stream, "--force")


def run(args: argparse.Namespace) -> None:
    address = urlsplit(args.server)
    if address.scheme != "nats" or address.hostname != "127.0.0.1" or address.username:
        raise ValueError("use an isolated loopback NATS benchmark broker")
    plan = measurement_plan(periodic=args.periodic)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "provenance.json", provenance(args))
    suffix = uuid.uuid4().hex
    cli = [str(args.nats), "--server", args.server, "--no-context", "--timeout=3s"]
    result = measure_stream(args, cli, f"CF_BENCH_{suffix}", f"cf.bench.{suffix}", plan)
    elapsed = time.monotonic() - started
    if elapsed > plan["wall_clock_budget_seconds"]:
        raise TimeoutError(
            "the fixed JetStream benchmark exceeded the measurement budget"
        )
    times = [observation["collect_seconds"] for observation in result["samples"]]
    result.update(
        {
            "plan": plan,
            "runner_seconds": elapsed,
            "collect_median_ms": statistics.median(times) * 1000,
            "collect_p95_ms": linear_percentile(times, 0.95) * 1000,
        }
    )
    write_json(args.output / "results.json", result)
    print(
        f"JetStream {plan['checkpoint_policy']} "
        f"median {result['collect_median_ms']:.3f} ms, "
        f"p95 {result['collect_p95_ms']:.3f} ms"
    )


def terminate(signum: int, _frame: FrameType | None) -> NoReturn:
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--nats", type=Path, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--periodic", action="store_true")
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    args.nats = args.nats.resolve(strict=True)
    args.output = args.output.resolve()
    signal.signal(signal.SIGTERM, terminate)
    run(args)


if __name__ == "__main__":
    main()
