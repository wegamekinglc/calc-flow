"""Paired comparison of the five workloads in plan.md."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

from scripts.benchmark_suite.measure import measure_case
from scripts.benchmark_suite.provenance import harness_sha256
from scripts.benchmark_suite.report import ROUNDS, SAMPLES
from scripts.toolkit import sha256_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUN = ROOT / "target/native-expr-pr"
WORKER = RUN / "worker"
OUTPUT = RUN / "results"
BASE = "1d1e6d549a9b35a470e9bdc9c52f8e35a389e894"
HEAD = "af023faf381550942a75c4e1c3dbae2ddeefc276"
SIDES = ("baseline", "candidate")


def comparisons():
    for api, scenario, rows in (
        ("chain", "shared", 500_000),
        ("batch", "outputs", 10_000_000),
        ("compute", "outputs", 10_000_000),
        ("sce05", "sce05", 1_000_000),
        ("short", "projection", 100_000),
    ):
        yield dict(
            api=api,
            scenario=scenario,
            family="native-batch",
            backend="calc-flow-batch",
            rows=rows,
            scope="compute-to-arrow" if api == "compute" else "compiled-batch-to-arrow",
            id=f"{api}/main-candidate",
            modes=["main", "candidate"],
        )


def cpu_times():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            name, *fields = line.split()
            result[int(name[3:])] = list(map(int, fields[:8]))
    return result


def pin() -> dict:
    before = cpu_times()
    time.sleep(1)
    busy = {
        i: 1 - (v[3] - before[i][3]) / max(1, sum(v) - sum(before[i]))
        for i, v in cpu_times().items()
    }
    selected = []
    used = 0
    for i in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{i}/topology")
        mask = int((topology / "thread_siblings").read_text().replace(",", ""), 16)
        if mask & used or max(v for j, v in busy.items() if mask & (1 << j)) > 0.20:
            continue
        selected.append(i)
        used |= mask
        if len(selected) == 4:
            break
    if len(selected) < 4:
        raise SystemExit("Four idle cores required")
    os.sched_setaffinity(0, selected)
    return {"selected": selected, "initial_busy_fractions": busy}


def install_cases():
    # Only change the workload factory in the isolated copy of the suite.
    for folder in ("scripts", "benchmarks"):
        shutil.copytree(
            ROOT / folder,
            WORKER / folder,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "target"),
        )
    shutil.copyfile(HERE / "cases.py", WORKER / "cases.py")
    worker = WORKER / "scripts/benchmark_suite/worker.py"
    original = worker.read_text()
    factory = "    active = _create_case(case, root)"
    if original.count(factory) != 1:
        raise ValueError("unexpected worker factory")
    worker.write_text(
        original.replace(
            factory, "    from cases import Study\n    active = Study(case)"
        )
    )


def memory():
    info = Path("/proc/meminfo").read_text().splitlines()
    values = {
        line.split(":")[0]: int(line.split()[1])
        for line in info
        if line.startswith(("MemAvailable:", "SwapFree:"))
    }
    full = Path("/proc/pressure/memory").read_text().splitlines()[1]
    return dict(
        elapsed=time.monotonic(),
        available_kib=values["MemAvailable"],
        swap_free_kib=values["SwapFree"],
        full_us=int(full.split("total=")[1]),
    )


def provenance():
    paths = [HERE / name for name in ("cases.py", "measure.py", "plan.md")]
    paths += [
        ROOT / "Cargo.lock",
        ROOT / "benchmarks/requirements.lock",
        WORKER / "scripts/benchmark_suite/worker.py",
        *[RUN / f"sites/{mode}/calc_flow/_native.so" for mode in ("main", "candidate")],
    ]
    return dict(
        base=BASE,
        head=HEAD,
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        harness=harness_sha256(),
        platform=platform.platform(),
        cpu=next(
            x.split(":", 1)[1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if x.startswith("model name")
        ),
        profile="portable release, LTO off, 16 codegen units",
        rustc=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        sha256={str(p.relative_to(ROOT)): sha256_file(p) for p in paths},
        **pin(),
    )


async def collect():
    start = time.monotonic()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    install_cases()
    cases = list(comparisons())
    if (len(cases), ROUNDS, SAMPLES) != (5, 2, 10):
        raise ValueError("fixed measurement plan drift")
    prov = provenance()
    report = {
        "plan": cases,
        "rounds": ROUNDS,
        "samples": SAMPLES,
        "provenance": prov,
        "budget_s": 600,
        "results": [],
    }
    print("affinity", prov["selected"], flush=True)
    try:
        async with asyncio.timeout(580 - (time.monotonic() - start)):
            for i, case in enumerate(cases):
                sites = {
                    side: (RUN / f"sites/{mode}", WORKER)
                    for side, mode in zip(SIDES, case["modes"], strict=True)
                }
                releases = {
                    k: {
                        "native_sha256": prov["sha256"][
                            str((site / "calc_flow/_native.so").relative_to(ROOT))
                        ]
                    }
                    for k, (site, _) in sites.items()
                }
                before = memory()
                row = await measure_case(
                    case, "interleaved", sites, releases, OUTPUT / f"case-{i:02d}"
                )
                row["host_memory"] = [before, memory()]
                report["results"].append(row)
                (OUTPUT / f"{i:02d}.json").write_text(json.dumps(row, allow_nan=False))
                print(
                    case["id"],
                    round(time.monotonic() - start, 2),
                    row.get("result", {}).get("verdict"),
                    row.get("error", ""),
                    flush=True,
                )
                if row["status"] != "ok":
                    report["stopped"] = "worker failure"
                    break
                for r in row["evidence"]:
                    for side, mode in zip(SIDES, case["modes"], strict=True):
                        if any(x["mode"] != mode for x in r["samples"][side]):
                            raise ValueError("incorrect worker variant")
    except asyncio.CancelledError:
        report["stopped"] = "interrupted"
        raise
    except TimeoutError:
        report["stopped"] = "measurement budget exhausted"
    finally:
        report["remaining"] = len(cases) - len(report["results"])
        report["elapsed_s"] = time.monotonic() - start
        with gzip.open(OUTPUT / "evidence.json.gz", "wt") as file:
            json.dump(report, file, allow_nan=False)
    return int(bool(report.get("remaining") or report.get("stopped")))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(collect()))
