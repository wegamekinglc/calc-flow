"""DAL-673 attribution only. These instrumented wheels are not gate evidence."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from scripts.benchmark_suite import catalog, measure, process, report, validation
from scripts.benchmark_suite.provenance import harness_sha256
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import sha256_file, wheel_native_sha256, write_json

ROOT = process.ROOT
OUT = ROOT / "target/dal673"
PATCH = ROOT / "scripts/dal673_asof.patch"
CASE_ID = "engines/10000000/calc-flow-sql/asof_join"
ROWS = 10_000_000
SIDES = ("baseline", "candidate")
# Original manifests from run 51562194306 and preflighted, patched source trees.
ORIGINAL = {
    "baseline": "52e18c3b584e4c5509cc3ff1b4db22404118b987f163f2217a32636d6fc9c141",
    "candidate": "0b5c31a8fb82dd01821e805440c57273c64a5268b5dc68a7c34e93ba3c342cbb",
}
PATCHED = {
    "baseline": "a71272a1dcbddabbf7f749e789fd6e27ca1832ff7031020a9bd90c6513acd61a",
    "candidate": "e3aeeec0de262e2d8a4301a73fcc85c79d9c2f4e385c8022f8e098157ce32cfd",
}


def segments(metric: dict, elapsed: int) -> dict:
    timing = metric.get("asof_timing")
    if (
        not timing
        or timing["parallelism"] != 4
        or metric["effective_target_partitions"] != 4
        or metric["configured_batch_size"] != 8192
        or metric["output_rows"] != ROWS
        or metric["physical_planning_count"] != 1
        or metric.get("diagnostics_collected")
    ):
        raise ValueError("expected one four-lane CalcFlowOrderedAsofExec plan")
    queue = timing["queue_ns"]
    scan = timing["left_scan_ns"] + (timing["right_scan_ns"] or 0)
    physical = metric["physical_planning_ns"]
    if min(queue, scan) <= 0 or not queue + scan < physical <= elapsed:
        raise ValueError("invalid timing boundaries")
    return {
        "queue_ns": queue,
        "scan_ns": scan,
        "other_physical_ns": physical - queue - scan,
        "physical_planning_ns": physical,
        "end_to_end_ns": elapsed,
    }


async def build_diagnostic(side: str) -> None:
    from scripts.profile_warm_stream import build, source_identity

    source, output = ROOT / "target" / side, OUT / side
    original = await source_identity(source)
    expected = os.environ["BASE" if side == "baseline" else "HEAD_SHA"]
    if (
        not original["git_clean"]
        or original["git_sha"] != expected
        or original["source_sha256"] != ORIGINAL[side]
    ):
        raise ValueError(f"{side} differs from the scheduled source")
    write_json(output / "original.json", original)
    await process.command(
        ["git", "apply", str(PATCH)], cwd=source, log=output / "apply.log"
    )
    patched = await source_identity(source)
    if patched != {**original, "git_clean": False, "source_sha256": PATCHED[side]}:
        raise ValueError("only the reviewed timing overlay is allowed")
    # Use the suite's release build command, retaining the actual patched identity.
    # Discard only this arm's Cargo target before the second cold build.
    with TemporaryDirectory(dir=ROOT / "target") as target:
        await build(
            argparse.Namespace(source=source, output=output, target=Path(target))
        )


async def checked_build(side: str) -> dict:
    from scripts.profile_warm_stream import source_identity

    manifest = json.loads((OUT / side / "build.json").read_text())
    source = await source_identity(ROOT / "target" / side)
    wheel = Path(manifest["wheel"])
    if (
        source["source_sha256"] != PATCHED[side]
        or any(manifest[key] != value for key, value in source.items())
        or manifest["build_profile"] != "release"
        or sha256_file(wheel) != manifest["wheel_sha256"]
        or wheel_native_sha256(wheel) != manifest["native_sha256"]
    ):
        raise ValueError(f"{side} diagnostic wheel or inputs changed")
    return {**manifest, "wheel_path": str(wheel)}


def summarize(row: dict) -> dict:
    pairs = []
    input_hash = row["evidence"][0]["samples"]["baseline"][0]["input_sha256"]
    previous_end = 0
    for index, evidence in enumerate(row["evidence"]):
        samples = evidence["samples"]
        for i, (a, b) in enumerate(
            zip(samples["baseline"], samples["candidate"], strict=True)
        ):
            for sample in (a, b) if i % 2 == 0 else (b, a):
                if sample["input_sha256"] != input_hash:
                    raise ValueError("different ASOF inputs")
                if sample["started_ns"] < previous_end:
                    raise ValueError("overlap or incorrect AB/BA order")
                previous_end = sample["started_ns"] + sample["phases"]["end_to_end_ns"]
            pairs.append(
                {
                    "round": index,
                    "pair": i,
                    "order": "AB" if i % 2 == 0 else "BA",
                    "A": a["phases"],
                    "B": b["phases"],
                }
            )
    stats = {}
    for field in pairs[0]["A"]:
        deltas = [p["B"][field] - p["A"][field] for p in pairs]
        stats[field] = {
            "paired_median_delta_ns": median(deltas),
            "AB_median_delta_ns": median(deltas[::2]),
            "BA_median_delta_ns": median(deltas[1::2]),
            "round_intervals_pct": [
                paired_round(
                    [p["A"][field] for p in pairs if p["round"] == r],
                    [p["B"][field] for p in pairs if p["round"] == r],
                )
                for r in range(report.ROUNDS)
            ],
        }
    return {
        "input_sha256": input_hash,
        "phases": stats,
        "pairs": pairs,
        "end_to_end": row["result"],
    }


async def collect() -> None:
    shard = catalog.get_shard("engines-10000000")
    (case,) = [c for c in catalog.shard_cases(shard) if c["id"] == CASE_ID]
    ids = catalog.baseline_case_ids(ROOT / "target/baseline", shard)
    if (
        not ids
        or catalog.comparison_kind(case, ids) != "interleaved"
        or (case["rows"], catalog.worker_thread_count(case)) != (ROWS, 4)
        or (report.ROUNDS, report.SAMPLES, report.THRESHOLD_PERCENT) != (2, 10, 5)
        or (measure.ROUNDS, measure.SAMPLES) != (2, 10)
    ):
        raise ValueError("scheduled comparison contract changed")
    builds = {s: await checked_build(s) for s in SIDES}
    a, b = builds.values()
    if a["command"][:-1] != b["command"][:-1] or any(
        a[k] != b[k] for k in ("rustc", "python", "cargo_lock_sha256")
    ):
        raise ValueError("mismatched build configurations")
    write_json(
        OUT / "provenance.json",
        {
            "purpose": "diagnosis only",
            "workflow_sha": os.environ["GITHUB_SHA"],
            "harness_sha256": harness_sha256(),
            "patch_sha256": sha256_file(PATCH),
            "requirements_sha256": sha256_file(ROOT / "benchmarks/requirements.lock"),
            "builds": builds,
            "case": case,
        },
    )
    workers = {s: (await process.install(builds[s], OUT / s), ROOT) for s in SIDES}
    row = await measure.measure_case(
        {**case, "dal673_asof": True}, "interleaved", workers, builds, OUT / "raw"
    )
    write_json(OUT / "result.json", row)
    if row["status"] != "ok":
        raise RuntimeError(row["error"])
    validation._validate_evidence(row, builds)
    summary = summarize(row)
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary["phases"], indent=2))
    print("Instrumented end-to-end comparison", row["result"])


async def main(mode: str) -> None:
    host = json.loads((OUT / "dal673-cpu.json").read_text())
    if not host["eligible"] or host["run"] != os.environ["GITHUB_RUN_ID"]:
        raise ValueError("missing same-run EPYC evidence")
    if mode in SIDES:
        await build_diagnostic(mode)
    elif mode == "measure":
        os.sched_setaffinity(0, host["affinity"][:4])
        # Reserve cleanup time inside the 600-second total wall budget.
        async with asyncio.timeout(560):
            await collect()
    else:
        raise ValueError("unknown diagnostic operation")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
