"""Measure the finite Kafka project against independent kcat readback."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import platform
import signal
import statistics
import subprocess  # nosec B404
import time
from pathlib import Path
from types import FrameType
from typing import NoReturn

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
    ROOT / "crates/calc-flow-connectors/Cargo.toml",
    ROOT / "crates/calc-flow-connectors/examples/kafka_history_benchmark.rs",
    ROOT / "crates/calc-flow-connectors/src/kafka.rs",
    ROOT / "crates/calc-flow-connectors/src/kafka/finite.rs",
)


def kcat_call(command: list[str], payload: str = "") -> str:
    # An operator provides the trusted kcat executable. It receives fixed argv.
    return subprocess.run(  # nosec B603  # nosemgrep
        command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
        input=payload,
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
        shell=False,
    ).stdout


def read_partition(client: list[str], partition: int) -> list:
    output = kcat_call(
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
    return [json.loads(line) for line in output.splitlines()]


def prepare_fixture(client: list[str], count: int) -> list:
    if any(read_partition(client, partition) for partition in range(2)):
        raise ValueError("expected a freshly created empty topic")
    result = []
    for partition in range(2):
        rows = [
            {"partition_id": partition, "record_id": index, "label": f"row-{index}"}
            for index in range(count)
        ]
        text = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
        kcat_call([*client, "-P", "-p", str(partition)], payload=text)
        observed = read_partition(client, partition)
        if observed != rows:
            raise ValueError("kcat readback differs from the synthetic fixture")
        result.append(observed)
    return result


def expected_rows(observed: list, starts: dict[str, int]) -> list[tuple[int, int]]:
    return [
        (row["partition_id"], row["record_id"])
        for partition, start in sorted(starts.items(), key=lambda entry: int(entry[0]))
        for row in observed[int(partition)][start:]
    ]


def run_worker(argv: list[str], target: Path) -> str:
    # The worker binary and taskset/time wrappers run in a private process group.
    with subprocess.Popen(  # nosec B603  # nosemgrep
        argv,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        shell=False,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=15)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
    if stderr:
        (target / "worker-error.log").write_text(stderr, encoding="utf-8")
    if process.returncode:
        raise RuntimeError(f"Kafka history worker exited {process.returncode}")
    return stdout


def run_one(command: list[str], target: Path, expected: list[tuple[int, int]]) -> dict:
    target.mkdir()
    output = target / "rows.csv"
    usage = target / "usage.csv"
    argv = [
        *command[:3],
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage),
        *command[3:],
        str(output),
    ]
    started = time.monotonic()
    raw = run_worker(argv, target)
    wall_seconds = time.monotonic() - started
    (target / "worker.json").write_text(raw + "\n", encoding="utf-8")
    with output.open(newline="", encoding="utf-8") as stream:
        actual = [
            (int(partition), int(index)) for partition, index in csv.reader(stream)
        ]
    # Parallel scans can interleave partitions. A stable sort by partition alone
    # preserves delivery order within each partition for comparison with kcat.
    actual.sort(key=lambda row: row[0])
    if actual != expected:
        raise ValueError(
            "finite connector output differs from independently read Kafka values"
        )
    user, system, rss = usage.read_text(encoding="utf-8").strip().split(",")
    return {
        **json.loads(raw),
        "wall_seconds": wall_seconds,
        "user_cpu_seconds": float(user),
        "system_cpu_seconds": float(system),
        "max_rss_kib": int(rss),
        "verified_rows": len(actual),
        "values_sha256": fingerprint_json(actual),
        "csv_sha256": sha256_file(output),
    }


def measure_case(args, case: dict, plan: dict, observed: list) -> dict:
    starts = case["start_offsets"]
    command = [
        require_executable("taskset"),
        "-c",
        args.cpu,
        str(args.binary),
        args.broker,
        args.topic,
        json.dumps(starts, separators=(",", ":")),
    ]
    root = args.output / case["name"]
    root.mkdir()
    expected = expected_rows(observed, starts)
    for warmup in range(plan["warmups_per_case"]):
        run_one(command, root / f"warmup-{warmup}", expected)
    samples = [
        run_one(command, root / f"sample-{sample}", expected)
        for sample in range(plan["samples_per_case"])
    ]
    values = [sample["collect_seconds"] for sample in samples]
    return {
        "name": case["name"],
        "argv_prefix": command,
        "oracle_values_sha256": fingerprint_json(expected),
        "samples": samples,
        "collect_median_ms": statistics.median(values) * 1000,
        "collect_p95_ms": linear_percentile(values, 0.95) * 1000,
    }


def provenance(args) -> dict:
    return {
        "git_sha": git_output(ROOT, "rev-parse", "HEAD"),
        "git_tracked_status": git_output(ROOT, "status", "--porcelain", "-uno"),
        "binary_sha256": sha256_file(args.binary),
        "kcat_sha256": sha256_file(args.kcat),
        "kcat_version": command_output([str(args.kcat), "-V"], timeout=5),
        "rustc": command_output(["rustc", "--version", "--verbose"], timeout=5),
        "platform": platform.platform(),
        "cpu": args.cpu,
        "host_cpu": json.loads(command_output(["lscpu", "--json"], timeout=5)),
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in SOURCES
        },
    }


def run(args) -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    begin = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "provenance.json", provenance(args))
    client = [str(args.kcat), "-b", args.broker, "-t", args.topic]
    fixture = prepare_fixture(client, plan["records_per_partition"])
    write_json(args.output / "fixture.json", fixture)
    cases = [measure_case(args, case, plan, fixture) for case in plan["cases"]]
    elapsed = time.monotonic() - begin
    if elapsed > plan["wall_clock_budget_seconds"]:
        raise TimeoutError(
            "finite Kafka benchmark exceeded its fixed measurement budget"
        )
    write_json(
        args.output / "results.json", {"cases": cases, "runner_seconds": elapsed}
    )
    for case in cases:
        print(
            f"{case['name']}: {case['collect_median_ms']:.3f} ms median, "
            f"{case['collect_p95_ms']:.3f} ms p95"
        )


def terminate(signum: int, _frame: FrameType | None) -> NoReturn:
    # A workflow deadline must unwind into the isolated worker's group cleanup.
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--kcat", type=Path, required=True)
    parser.add_argument("--broker", required=True)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.kcat = args.kcat.resolve(strict=True)
    args.binary = args.binary.resolve(strict=True)
    args.output = args.output.resolve()
    signal.signal(signal.SIGTERM, terminate)
    run(args)


if __name__ == "__main__":
    main()
