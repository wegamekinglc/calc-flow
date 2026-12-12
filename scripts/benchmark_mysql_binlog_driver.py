"""Archive the two absolute MySQL driver diagnostics with exact provenance."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from subprocess import CalledProcessError  # nosec B404
from typing import Any

from scripts.toolkit import (
    command_output,
    git_output,
    linear_percentile,
    sha256_file,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "benchmarks/mysql-binlog-driver"
PLAN = PROFILE / "plan.json"
SOURCES = (
    PLAN,
    PROFILE / "probe/Cargo.toml",
    PROFILE / "probe/Cargo.lock",
    PROFILE / "probe/src/main.rs",
    PROFILE / "probe/src/measure.rs",
    PROFILE / "probe/src/verify.rs",
    Path(__file__).resolve(),
)


def summarize_case(case: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    samples = case["samples"]
    if len(samples) != plan["samples_per_case"]:
        raise ValueError("missing sample")
    expected = plan["rows_per_operation"] * len(plan["operations"])
    if any(sample["verified_changes"] != expected for sample in samples):
        raise ValueError("unverified row changes")
    times = [sample["elapsed_ns"] for sample in samples]
    if min(times) <= 0:
        raise ValueError("invalid timer sample")
    return {
        "mode": case["mode"],
        "verified_changes_per_sample": expected,
        "samples": len(times),
        "median_ms": linear_percentile(times, 0.5) / 1_000_000,
        "p95_ms": linear_percentile(times, 0.95) / 1_000_000,
    }


def summarize(data: dict[str, Any], plan: dict[str, Any]) -> list[dict[str, Any]]:
    profiles = data["profiles"]
    if profiles["warmups_per_case"] != plan["warmups_per_case"]:
        raise ValueError("unexpected warmup count")
    if profiles["rows_per_operation"] != plan["rows_per_operation"]:
        raise ValueError("unexpected workload")
    if [case["mode"] for case in profiles["cases"]] != [
        case["name"] for case in plan["cases"]
    ]:
        raise ValueError("unexpected cases")
    return [summarize_case(case, plan) for case in profiles["cases"]]


def provenance(binary: Path) -> dict[str, Any]:
    return {
        "git_sha": git_output(ROOT, "rev-parse", "HEAD"),
        "git_tracked_status": git_output(ROOT, "status", "--porcelain", "-uno"),
        "argv": [str(binary.relative_to(ROOT))],
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in SOURCES
        },
        "binary_sha256": sha256_file(binary),
        "rustc": command_output(["rustc", "--version", "--verbose"], timeout=5),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "runner_cpu_count": os.cpu_count(),
        "runner_cpu_affinity_count": len(os.sched_getaffinity(0)),
        "runtime_url_env": "CALC_FLOW_MYSQL_BINLOG_TEST_URL",
    }


def run(binary: Path, output: Path) -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "provenance.json", provenance(binary))
    started = time.monotonic()
    try:
        raw = command_output(
            [str(binary)], cwd=ROOT, timeout=plan["outer_wall_clock_budget_seconds"]
        )
    except CalledProcessError as error:
        (output / "worker-error.log").write_text(error.stderr or "", encoding="utf-8")
        raise RuntimeError(f"binlog probe exited with {error.returncode}") from error
    duration = time.monotonic() - started
    (output / "raw.json").write_text(raw + "\n", encoding="utf-8")
    profiles = summarize(json.loads(raw), plan)
    write_json(
        output / "summary.json",
        {
            "kind": plan["kind"],
            "worker_wall_clock_seconds": duration,
            "profiles": profiles,
        },
    )
    for case in profiles:
        print(
            f"MySQL binlog {case['mode']}: {case['median_ms']:.3f} ms median, "
            f"{case['p95_ms']:.3f} ms p95 ({case['samples']} samples)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.binary.resolve(strict=True), args.output)


if __name__ == "__main__":
    main()
