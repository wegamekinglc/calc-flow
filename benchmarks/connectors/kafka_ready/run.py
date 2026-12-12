"""Compare ready-only Kafka batching with independent partition readback."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import signal
import statistics
import subprocess  # nosec B404
import time
from dataclasses import dataclass
from pathlib import Path

from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import (
    command_output,
    git_output,
    require_executable,
    sha256_file,
    write_json,
)

ROWS = 1024
ROUNDS = 2
PAIRS = 10
BUDGET = 600
ABSOLUTE_SAMPLES = 10


def client_call(command, text=""):
    # CLI selects the trusted operator-installed kcat. Topic and arguments are fixed.
    return subprocess.run(  # nosec B603  # nosemgrep
        command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
        input=text,
        text=True,
        capture_output=True,
        timeout=25,
        check=True,
        shell=False,
    ).stdout


def partition_rows(client, partition):
    text = client_call(
        [
            *client,
            "-C",
            "-q",
            "-p",
            str(partition),
            "-o",
            "beginning",
            "-e",
            "-X",
            "isolation.level=read_committed",
        ]
    )
    return [json.loads(line) for line in text.splitlines()]


def seed_fixture(client, values):
    for partition in range(len(values)):
        if partition_rows(client, partition):
            raise ValueError(
                f"benchmark topic has existing rows in partition {partition}"
            )
    for partition, expected in enumerate(values):
        payload = "".join(
            json.dumps(row, separators=(",", ":")) + "\n" for row in expected
        )
        client_call([*client, "-P", "-p", str(partition)], payload)
        if partition_rows(client, partition) != expected:
            raise ValueError(
                f"kcat did not read back the input fixture for partition {partition}"
            )


@dataclass(frozen=True, slots=True)
class Measurement:
    binary: Path
    broker: str
    topic: str
    cpu: str
    values: list[list[dict[str, int]]]
    deadline: float


def poll_worker(process, target, deadline):
    first = None
    while time.monotonic() < deadline:
        if first is None and target.is_file() and target.stat().st_size:
            first = time.monotonic()
        status = process.poll()
        if status:
            raise RuntimeError(f"Kafka worker exited {status}")
        if status is not None and first is not None:
            return first
        time.sleep(0.002)
    raise TimeoutError("worker did not publish within the acquisition budget")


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
        ) as process,
    ):
        try:
            return poll_worker(process, target, deadline)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def verify_rows(target, expected):
    groups = [[] for _ in expected]
    with target.open(newline="") as content:
        for row in csv.reader(content):
            partition, index = map(int, row)
            if not 0 <= partition < len(groups):
                raise ValueError(f"unexpected partition {partition}")
            groups[partition].append({"partition_id": partition, "record_id": index})
    if groups != expected:
        raise ValueError(
            "delivered partitions differ from independently verified input"
        )
    return hashlib.sha256(json.dumps(groups).encode()).hexdigest()


def measure(run, root, arm, extra=()):
    root.mkdir()
    target = root / "rows.csv"
    usage = root / "usage.csv"
    command = [
        require_executable("taskset"),
        "-c",
        run.cpu,
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage),
        str(run.binary),
        run.broker,
        run.topic,
        str(root),
        arm,
        *extra,
    ]
    began = time.monotonic()
    first = invoke(command, root, target, min(began + 30, run.deadline))
    digest = verify_rows(target, run.values)
    drain = time.monotonic() - began
    receipt = json.loads((root / "worker.json").read_text())
    if (
        receipt["rows"] != ROWS * len(run.values)
        or receipt["delivery"] != "at_least_once"
    ):
        raise ValueError(f"unexpected worker receipt: {receipt}")
    user, system, rss = map(float, usage.read_text().split(","))
    return {
        **receipt,
        "first_visible_seconds": first - began,
        "verified_drain_seconds": drain,
        "verified_sha256": digest,
        "cpu_seconds": user + system,
        "peak_rss_kib": rss,
    }


def median_metrics(samples):
    return {
        key: statistics.median(sample[key] for sample in samples)
        for key in (
            "first_visible_seconds",
            "verified_drain_seconds",
            "batches",
            "cpu_seconds",
            "peak_rss_kib",
        )
    }


def summarize(rounds):
    per_arm = {
        arm: median_metrics([pair[arm] for round_ in rounds for pair in round_])
        for arm in ("baseline", "candidate")
    }
    comparisons = [
        paired_round(
            [pair["baseline"]["verified_drain_seconds"] for pair in round_],
            [pair["candidate"]["verified_drain_seconds"] for pair in round_],
        )
        for round_ in rounds
    ]
    return {"medians": per_arm, "paired_intervals": comparisons}


def samples(run, output, report):
    for round_index in range(ROUNDS):
        round_ = []
        report["rounds"].append(round_)
        for pair_index in range(PAIRS):
            arms = ("baseline", "candidate")
            if (round_index + pair_index) % 2:
                arms = arms[::-1]
            pair = {}
            round_.append(pair)
            for arm in arms:
                root = output / f"round-{round_index}-pair-{pair_index}-{arm}"
                pair[arm] = measure(run, root, arm)
                write_json(output / "results.json", report)


def identities(binary):
    worker = Path("crates/calc-flow-connectors/examples/kafka_ready_benchmark.rs")
    connector = Path("crates/calc-flow-connectors/src/kafka")
    return {
        "binary": sha256_file(binary),
        "worker": sha256_file(worker),
        "harness": sha256_file(Path(__file__)),
        "lockfile": sha256_file(Path("Cargo.lock")),
        "entry": sha256_file(connector.with_suffix(".rs")),
        "batching": sha256_file(connector / "ready_batch.rs"),
    }


def collect_profile(run, output, profile, report):
    if profile == "paired":
        for arm in ("baseline", "candidate"):
            measure(run, output / f"warmup-{arm}", arm)
        samples(run, output, report)
        return summarize(report["rounds"])

    measure(run, output / f"warmup-{profile}", profile)
    observations = []
    report["absolute"] = observations
    for index in range(ABSOLUTE_SAMPLES):
        observations.append(measure(run, output / f"{profile}-{index}", profile))
        write_json(output / "results.json", report)
    return {"medians": {profile: median_metrics(observations)}}


def collect(run, output, client, profile):
    began = time.monotonic()
    output.mkdir(parents=True)
    report = {
        "status": "incomplete",
        "profile": profile,
        "rounds": [],
        "sha256": identities(run.binary),
        "revision": git_output(Path.cwd(), "rev-parse", "HEAD"),
        "topic": run.topic,
        "observer_cpus": sorted(os.sched_getaffinity(0)),
        "engine_cpu": run.cpu,
        "rows_per_partition": ROWS,
        "partitions": len(run.values),
        "kcat": command_output([str(client), "-V"], timeout=15),
    }
    try:
        seed_fixture([str(client), "-b", run.broker, "-t", run.topic], run.values)
        report["summary"] = collect_profile(run, output, profile, report)
        if (
            identities(run.binary) != report["sha256"]
            or time.monotonic() >= run.deadline
        ):
            raise ValueError("benchmark identities changed or deadline expired")
        report["status"] = "complete"
    finally:
        report["elapsed_seconds"] = time.monotonic() - began
        write_json(output / "results.json", report)
    print(json.dumps(report["summary"], indent=2))


def fixture_values(profile):
    partitions = 1 if profile == "single" else 2
    return [
        [{"partition_id": part, "record_id": index} for index in range(ROWS)]
        for part in range(partitions)
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("--binary", "--kcat", "--output"):
        cli.add_argument(flag, type=Path, required=True)
    for flag in ("--broker", "--topic", "--cpu"):
        cli.add_argument(flag, required=True)
    cli.add_argument(
        "--profile", choices=("paired", "ordinary", "single"), default="paired"
    )
    args = cli.parse_args()
    host, _, port = args.broker.rpartition(":")
    if (
        host not in ("localhost", "127.0.0.1")
        or not port.isdigit()
        or not args.topic.startswith("cf-kafka-ready-")
    ):
        cli.error("use a disposable loopback Kafka broker and cf-kafka-ready- topic")
    run = Measurement(
        args.binary.resolve(strict=True),
        args.broker,
        args.topic,
        args.cpu,
        fixture_values(args.profile),
        time.monotonic() + BUDGET,
    )
    collect(run, args.output.resolve(), args.kcat.resolve(strict=True), args.profile)


if __name__ == "__main__":
    main()
