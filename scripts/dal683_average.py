"""One-run DAL-683 diagnostic using the unmodified scheduled engine worker."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

from scripts import profile_warm_stream
from scripts.benchmark_suite import catalog, measure, process, report, validation
from scripts.benchmark_suite.legacy import validate_sources
from scripts.benchmark_suite.provenance import harness_sha256
from scripts.benchmark_suite.release import load_release
from scripts.toolkit import sha256_file, write_json

ROOT = process.ROOT
OUT = ROOT / "target/dal683-once"
CASE_ID = "engines/1000000/calc-flow-stream-1t/average"
SOURCES = {
    "release": "52e18c3b584e4c5509cc3ff1b4db22404118b987f163f2217a32636d6fc9c141",
    "main": "ada0827055ba591ae4f6a17cf85b4807ed00505b3e7008cbb2202f665f97f063",
    "control": "680d0b117e6a27f1db79f4bc584f89e72ddcff0ecf93ddbb0fe40560ca73634d",
}
# Original case, lock and final rolling state from complete suite run 51932348840.
HARNESS = "2c26b908c15d29cf836b22c987df1652e63d507dfe43c3c1b78488d1e06fdd0a"
LOCK = "14714c837d889de2a26ed8d1692535c33be6d8c04480bac0996a3ef37a4185c0"
BLOCK = "2a4eeae8baa0c8e3ded6c644c053f0e67fbf97efb9339a3a84a0c03a5f5ab679"


def source(name: str) -> Path:
    return ROOT / "target" / f"{name}-src"


def selected_case() -> dict:
    case = catalog.engine_cases(1_000_000)[77]
    if (
        harness_sha256() != HARNESS
        or case["id"] != CASE_ID
        or catalog.worker_thread_count(case) != 1
        or (measure.ROUNDS, measure.SAMPLES) != (2, 10)
        or (report.ROUNDS, report.SAMPLES, report.THRESHOLD_PERCENT) != (2, 10, 5)
    ):
        raise ValueError("scheduled case or gate changed")
    return case


async def check_sources() -> dict:
    identities = {}
    for name, digest in SOURCES.items():
        identity = await profile_warm_stream.source_identity(source(name))
        if identity != {
            "git_sha": os.environ["BASE" if name == "release" else "HEAD_SHA"],
            "git_clean": name != "control",
            "source_sha256": digest,
            "cargo_lock_sha256": LOCK,
        }:
            raise ValueError(f"unexpected {name} source: {identity}")
        identities[name] = identity
    return identities


async def check_builds() -> dict:
    sources = await check_sources()
    builds = {}
    for name, identity in sources.items():
        path = OUT / "builds" / name
        if name == "control":
            # The temporary overlay is deliberately recorded as git_clean=false.
            build = await profile_warm_stream._load_build(path / "build.json")
            build["wheel_path"] = build["wheel"]
        else:
            build = load_release(path / "release.json")
            await validate_sources({name: source(name)}, {name: build})
        if Path(build["source"]) != source(name) or any(
            build[key] != value for key, value in identity.items()
        ):
            raise ValueError(f"{name} wheel source identity changed")
        builds[name] = build
    if (
        len(
            {
                (b["rustc"], b["python"], tuple(b["command"][:-1]))
                for b in builds.values()
            }
        )
        != 1
        or len({b["native_sha256"] for b in builds.values()}) != 3
    ):
        raise ValueError("different build settings or duplicate native modules")
    return builds


def snapshot(cpus: list[int]) -> dict:
    times = psutil.cpu_times(percpu=True)
    return {
        "time": time.time(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "available": psutil.virtual_memory().available,
        "swap_io": list(psutil.swap_memory()[-2:]),
        "times": {str(i): times[i]._asdict() for i in cpus},
        "pressure": {
            name: Path("/proc/pressure", name).read_text() for name in ("cpu", "memory")
        },
    }


async def preflight(out: Path, groups: dict[int, list[int]], cpu: int | None) -> int:
    # Hosted runners have different CPU numbers. Select once before any timing.
    busy = await asyncio.to_thread(psutil.cpu_percent, interval=3, percpu=True)
    if cpu is None:
        cpu = min(groups, key=lambda i: (max(busy[j] for j in groups[i]), -i))
    siblings = groups[cpu]
    before = snapshot(siblings)
    write_json(
        out / "before.json",
        {
            **before,
            "cpu": cpu,
            "siblings": siblings,
            "busy_percent": busy,
        },
    )
    if max(busy[i] for i in siblings) > 10 or before["available"] < 4 * 2**30:
        raise RuntimeError("host not quiet or memory too low")
    os.sched_setaffinity(0, {cpu})
    return cpu


def checkpoint(folder: Path) -> tuple[datetime, str]:
    path = folder / "manifests"
    manifest = json.loads((path / "lineage/manifests/epoch-1.json").read_text())
    rolling = manifest["operators"]["result__cf_rolling"]
    (block,) = rolling["blocks"]
    if (
        manifest["format_version"] != 4
        or manifest["job_kind"] != "runner"
        or rolling["inline_metadata"]["state_layout_version"] != 7
        or block["sha256"] != BLOCK
        or sha256_file(path / block["relative_path"]) != BLOCK
    ):
        raise ValueError(f"unexpected rolling state in {folder}")
    return datetime.fromisoformat(manifest["created_at"]), rolling["state_fingerprint"]


def verify(row: dict, raw: Path) -> dict:
    warmups = []
    states = set()
    pairs = []
    for r, evidence in enumerate(row["evidence"]):
        previous = None
        for i in range(report.SAMPLES + 1):
            ends = []
            for side in ("baseline", "candidate"):
                folder = raw / f"round-{r}" / side
                end, state = checkpoint(folder / f"sample-{i + 1}")
                states.add(state)
                ends.append(end)
                if i == 0:
                    request = json.loads(
                        (folder / "request-0002.completed.json").read_text()
                    )
                    sample = request["response"]["warmup"]
                    warmups.append(sample)
                else:
                    sample = evidence["samples"][side][i - 1]
                    if sample["process_peak_rss_bytes"] <= 0:
                        raise ValueError("missing peak RSS")
                measure.validate_sample(sample)
                check = sample["correctness"]
                if check["rows"] != 1_000_000 or check["finite_rows"] != 1_000_000:
                    raise ValueError("incorrect output cardinality")
            if previous is not None and min(ends) <= previous:
                raise ValueError("out-of-order checkpoint evidence")
            previous = max(ends)
            if i:
                order = "AB" if ends[0] < ends[1] else "BA"
                if ends[0] == ends[1] or order != ("AB" if i % 2 else "BA"):
                    raise ValueError("unexpected pair order")
                a, b = row["baseline"][r][i - 1], row["candidate"][r][i - 1]
                pairs.append(
                    {
                        "round": r + 1,
                        "pair": i,
                        "order": order,
                        "baseline_seconds": a,
                        "candidate_seconds": b,
                        "change_pct": 100 * (b / a - 1),
                        "manifest_times_utc_A_B": [end.isoformat() for end in ends],
                    }
                )
    (fingerprint,) = states
    return {
        "pairs": pairs,
        "warmups": warmups,
        "state_fingerprint": fingerprint,
        "rolling_block_sha256": BLOCK,
        "verified_outputs_and_blocks": 44,
    }


async def compare(label: str, reference: str, builds: dict, out: Path) -> dict:
    case = selected_case()
    shard = catalog.get_shard("engines-1000000")
    ids = catalog.baseline_case_ids(source(reference), shard)
    if not ids or catalog.comparison_kind(case, ids) != "interleaved":
        raise ValueError("missing paired baseline in reference catalog")
    sides = {"baseline": builds[reference], "candidate": builds["main"]}
    if reference == "release":
        validation.validate_releases(sides, os.environ["BASE"], os.environ["HEAD_SHA"])
    # Isolate installs from uploaded evidence. Both workers use the frozen harness.
    workers = {
        side: (await process.install(build, ROOT / "target/sites" / label / side), ROOT)
        for side, build in sides.items()
    }
    raw = out / "case-77"
    row = await measure.measure_case(case, "interleaved", workers, sides, raw)
    write_json(out / "raw.json", row)
    if row["status"] != "ok":
        raise RuntimeError(row["error"])
    validation._validate_catalog_cases(
        {"baseline_case_ids": sorted(ids), "cases": [row], "releases": sides}, shard
    )
    gate = report.build_report([row], [])
    summary = {
        "A": reference,
        "B": "main",
        "result": report.comparison(row),
        "environment": row["evidence"][0]["environment"],
        "rss_median_bytes": report._process_peak_rss_medians(row),
        "rss_trend": report._process_rss_trend(row),
        "regressions": gate.regressions,
        "resource_errors": gate.resource_errors,
        "evidence_errors": gate.evidence_errors,
        **verify(row, raw),
    }
    write_json(out / "verified.json", summary)
    print(label, json.dumps(summary["result"]), flush=True)
    if (
        gate.resource_errors
        or gate.evidence_errors
        or row["result"] != summary["result"]
    ):
        raise ValueError("resource, evidence or gate validation failed")
    return summary


async def run() -> None:
    builds = await check_builds()
    write_json(OUT / "builds.json", builds)
    topology = {
        i: Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list")
        .read_text()
        .strip()
        for i in os.sched_getaffinity(0)
    }
    groups = {i: [j for j in topology if topology[i] == topology[j]] for i in topology}
    cpu = None
    results = {}
    for label, reference in (("impact", "release"), ("routing", "control")):
        out = OUT / "results" / label
        async with asyncio.timeout(180):
            cpu = await preflight(out, groups, cpu)
            try:
                current = await compare(label, reference, builds, out)
            finally:
                write_json(out / "after.json", snapshot(groups[cpu]))
        if current["environment"]["cpu_affinity"] != [cpu]:
            raise ValueError("worker CPU affinity changed")
        results[label] = current
    for key in ("environment", "state_fingerprint"):
        if results["impact"][key] != results["routing"][key]:
            raise ValueError(f"{key} changed between comparisons")
    # A timing regression still needs its second diagnostic comparison.
    if any(result["regressions"] for result in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        write_json(
            OUT / "provenance.json",
            {
                "case": selected_case(),
                "sources": asyncio.run(check_sources()),
                "harness_sha256": harness_sha256(),
                "requirements_sha256": sha256_file(
                    ROOT / "benchmarks/requirements.lock"
                ),
                "patch_sha256": sha256_file(OUT / "diagnostic-only.diff"),
                "run_id": os.environ["GITHUB_RUN_ID"],
                "workflow_sha": os.environ["GITHUB_SHA"],
                "cpu": Path("/proc/cpuinfo").read_text().split("\n\n")[0],
                "affinity": sorted(os.sched_getaffinity(0)),
            },
        )
    elif sys.argv[1:] == ["measure"]:
        asyncio.run(run())
    else:
        raise SystemExit("expected check or measure")
