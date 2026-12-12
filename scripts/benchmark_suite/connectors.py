"""Run scheduled connector rounds through the checked-in comparison CLI."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

from scripts.benchmark_suite.connector_catalog import ASSETS, CONNECTOR_MATRIX
from scripts.benchmark_suite.process import command
from scripts.toolkit import write_json

_DEPENDENCIES = {
    "calcflow": "CALC_FLOW_LOCAL_BENCH_BIN",
    "arroyo": "ARROYO_BIN",
    "risingwave": "RW_BIN",
}
_KAFKA = {
    "calcflow": ("transactional NDJSON", "per-shard checkpoint and Kafka ledger"),
    "arroyo": ("transactional JSON per record", "global checkpoints"),
    "risingwave": ("append-only JSON per record", "Hummock; non-transactional sink"),
}


def unavailable(case: dict) -> tuple[str, str] | None:
    scenario, engine = case["scenario"], case["backend"]
    if not case["capability"]:
        return "unsupported", "No matching connector capability"
    profile = CONNECTOR_MATRIX["scenarios"][scenario]
    if profile["blocker"]:
        reason = profile["blocker"]
        if engine == "calcflow":
            reason = f"No scheduled native {scenario} fixture and ID oracle. {reason}"
        elif scenario == "mysql-cdc":
            reason = (
                "The scheduled binary lacks the Java CDC connector distribution."
                if engine == "risingwave"
                else "Missing Debezium MySQL-to-Kafka bridge and finite CDC oracle."
            )
        return "blocked", reason
    if scenario == "file-sink" and engine == "arroyo":
        return "blocked", "Arroyo stages the bounded fixture without a committed drain"
    return None


def _runtime_dependencies(case: dict) -> list[str]:
    scenario, engine = case["scenario"], case["backend"]
    if scenario == "kafka":
        required = ["KAFKA_HOME", "JAVA_HOME", "CALC_FLOW_BENCH_BIN"]
        if engine != "calcflow":
            required.append(_DEPENDENCIES[engine])
    else:
        required = [_DEPENDENCIES[engine]]
        if scenario == "clickhouse-sink":
            required.append("CLICKHOUSE_BIN")
    return required


def deployment_gap(case: dict) -> tuple[str, str] | None:
    missing = [
        key
        for key in _runtime_dependencies(case)
        if not Path(os.environ.get(key) or "/nonexistent").exists()
    ]
    if shutil.which("taskset") is None:
        missing.append("taskset")
    if missing:
        return (
            "blocked",
            f"Missing scheduled runtime dependencies: {', '.join(missing)}",
        )
    return None


def cpu_budget() -> dict[str, str]:
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 3:
        return {}
    # Reserve one logical CPU each for the fixture and observer on a small runner.
    groups = {"broker": cpus[:1], "observer": cpus[1:2], "engine": cpus[2:6]}
    return {name: ",".join(map(str, group)) for name, group in groups.items()}


def _verified(raw: dict, case: dict) -> bool:
    if (
        raw.get("engine") != case["backend"]
        or raw.get("verified_unique") != case["rows"]
    ):
        return False
    if case["scenario"] == "kafka":
        return (
            raw.get("passed") is True
            and raw.get("verified_duplicates") == 0
            and raw.get("verified_prefixes") == [case["rows"] // 24] * 24
        )
    return raw.get("status") == "passed" and raw.get("scenario") == case["scenario"]


def verified_seconds(sample: dict, case: dict, head: str) -> float:
    raw = sample["result"]
    parameters = sample["configuration"]["parameters"]
    expected = (head, case["rows"], case["backend"], case["scenario"], 0)
    actual = (
        sample["configuration"]["checkout"],
        parameters["rows"],
        parameters["engines"],
        parameters["scenario"],
        parameters["window_seconds"],
    )
    if actual != expected or not _verified(raw, case):
        raise ValueError("connector evidence does not establish fixture correctness")
    seconds = raw["drain_seconds"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid connector drain duration")
    return seconds


async def connector_command(
    argv: list[str], log: Path, *, timeout: float = 240
) -> None:
    await command(
        [sys.executable, str(ASSETS / "owned.py"), *argv],
        cwd=ASSETS.parents[1],
        log=log,
        timeout=timeout,
    )


async def _sample(case: dict, directory: Path, masks: dict) -> dict:
    raw_path = directory / "raw"
    argv = [
        sys.executable,
        str(ASSETS / "run.py"),
        case["scenario"],
        "--engines",
        case["backend"],
        "--rows",
        str(case["rows"]),
        "--output",
        str(raw_path),
        "--timeout",
        "180",
    ]
    for role, mask in masks.items():
        argv.extend((f"--{role}-cpu", mask))
    try:
        await connector_command(argv, directory / "run.log")
    finally:
        # Only the normalized shard fragment uses the suite's results.json name.
        result = raw_path / "results.json"
        if result.exists():
            result.rename(raw_path / "connector-results.json")
    outcomes = json.loads((raw_path / "connector-results.json").read_text())
    if len(outcomes) != 1:
        raise ValueError("expected one engine result from the connector CLI")
    return {
        "result": outcomes[0],
        "configuration": json.loads((raw_path / "configuration.json").read_text()),
    }


async def measure_connectors(cases: list[dict], output: Path, head: str) -> list[dict]:
    masks = cpu_budget()
    measured = []
    for case in cases:
        declared = unavailable(case)
        deployment = None if declared else deployment_gap(case)
        if not masks and not declared and not deployment:
            deployment = (
                "blocked",
                "Need three distinct logical CPUs for engine, fixture and observer",
            )
        gap = declared or deployment
        if gap:
            status, reason = gap
            measured.append(
                {
                    **case,
                    "status": status,
                    "reason": reason,
                    "deployment_gap": deployment is not None,
                }
            )
        else:
            measured.append(await _measure_case(case, output, masks, head))
    return measured


async def _measure_case(case: dict, output: Path, masks: dict, head: str) -> dict:
    directory = output / case["scenario"] / case["backend"]
    samples = []
    try:
        for round_number in (1, 2):
            sample = await _sample(case, directory / f"round-{round_number}", masks)
            verified_seconds(sample, case, head)
            samples.append(sample)
    except (
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        return {
            **case,
            "status": "error",
            "error": str(error),
            "connector_samples": samples,
        }
    raw = samples[0]["result"]
    encoding, durability = (
        _KAFKA[case["backend"]]
        if case["scenario"] == "kafka"
        else (raw["encoding"], raw["durability"])
    )
    return {
        **case,
        "status": "ok",
        "correctness": True,
        "comparison": "new" if case["backend"] == "calcflow" else "external",
        "baseline": [],
        "candidate": [[verified_seconds(sample, case, head)] for sample in samples],
        "connector_samples": samples,
        "encoding": encoding,
        "durability": durability,
    }


async def run_connectors(shard: dict, report: dict, output: Path) -> None:
    from scripts.benchmark_suite.catalog import shard_cases

    output.mkdir(parents=True, exist_ok=True)
    report["cases"] = await measure_connectors(
        shard_cases(shard), output, report["connector_head"]
    )
    write_json(output / "results.json", report)
