"""Finite batch verification. Use the repository's matched-pair statistics."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from scripts.benchmark_suite.report import comparison, linear_percentile

HERE = Path(__file__).resolve().parent
BUILDS = Path(os.environ["T"]).resolve()
CASES = [
    ("sce14", 99968, 4, 30),
    ("asof_join", 200000, 1, 10),
    ("asof_join", 200000, 4, 10),
    ("average", 200000, 4, 10),
    ("sma20", 200000, 4, 10),
]
ARMS = ("base", "candidate")


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def summary(rounds, field, rows):
    def series(arm):
        return [[pair[arm][field] for pair in pairs] for pairs in rounds]

    left, right = map(series, ARMS)
    result = comparison(
        dict(
            id=field,
            family="engines",
            comparison="interleaved",
            correctness=True,
            baseline=left,
            candidate=right,
            rows=rows if field == "wall_ns" else None,
        )
    )
    result["base_p95"] = linear_percentile(sum(left, []), 0.95)
    if field == "wall_ns":
        result["rows_per_second"] = rows * 1e9 / result["head_p50"]
        result["base_rows_per_second"] = rows * 1e9 / result["base_p50"]
    return result


def worker_command(case, hashes, mode, arm):
    scenario, rows, threads, _ = case
    folder = BUILDS / arm
    env = dict(
        os.environ,
        BATCH_SHA=hashes[arm],
        BATCH_NATIVE=str(folder / "calc_flow/_native.so"),
        PYTHONPATH=str(folder) + os.pathsep + os.environ["PYTHONPATH"],
        TOKIO_WORKER_THREADS=str(threads),
        RAYON_NUM_THREADS=str(threads),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(BUILDS),
    )
    cmd = [
        "taskset",
        "-c",
        "2" if threads == 1 else "2,4,6,8",
        sys.executable,
        "-P",
        str(HERE / "worker.py"),
        scenario,
        str(rows),
        str(threads),
        mode,
    ]
    return cmd, env


def check_outputs(record, expected_rows, digest):
    if digest is None:
        digest = record["base"]["output"]
    for arm in ARMS:
        obs = record[arm]
        assert obs["check"]["passed"] and obs["check"]["rows"] == expected_rows
        assert obs["output"] == digest, (arm, digest, obs["output"])
    return digest


def run(case, hashes, mode):
    scenario, rows, threads, count = case
    name = f"{scenario}-{threads}"
    observations, preflight, identities = [], [], {}
    expected_rows = rows * (2 if scenario == "sce14" else 1)
    digest = None

    def verify(arm, response):
        signature = response["identity"]
        assert signature["sha"] == hashes[arm]
        assert identities.setdefault(arm, signature) == signature
        if len(identities) == 2:
            a, b = identities.values()
            assert dict(a, sha=None) == dict(b, sha=None)
        return response["sample"]

    for rep in range(2):
        samples = []
        with ExitStack() as stack:
            workers, warm = {}, {}
            if mode == "timing":
                for arm in ARMS:
                    cmd, env = worker_command(case, hashes, mode, arm)
                    proc = stack.enter_context(
                        subprocess.Popen(
                            cmd,
                            env=env,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            text=True,
                        )
                    )
                    workers[arm] = proc
                    warm[arm] = verify(arm, json.loads(proc.stdout.readline()))
                digest = check_outputs(warm, expected_rows, digest)
                preflight.append(warm)
            for index in range(count if mode == "timing" else 10):
                pair = {}
                for arm in ARMS if (index + rep) % 2 == 0 else ARMS[::-1]:
                    if mode == "timing":
                        proc = workers[arm]
                        proc.stdin.write("sample\n")
                        proc.stdin.flush()
                        pair[arm] = json.loads(proc.stdout.readline())
                    else:
                        cmd, env = worker_command(case, hashes, mode, arm)
                        response = subprocess.check_output(
                            cmd, env=env, text=True, timeout=30
                        )
                        pair[arm] = verify(arm, json.loads(response))
                digest = check_outputs(pair, expected_rows, digest)
                samples.append(pair)
            for proc in workers.values():
                proc.stdin.close()
                assert proc.wait(timeout=10) == 0
        observations.append(samples)
        print(name, mode, rep + 1, "done", flush=True)
    primary = "wall_ns" if mode == "timing" else "peak"
    stats = summary(observations, primary, rows)
    fields = (
        ("cpu_ns", "released")
        if mode == "timing"
        else ("before", "growth", "held", "released")
    )
    diagnostics = {
        field: {
            arm: statistics.median(
                [p[arm][field] for pair in observations for p in pair]
            )
            for arm in ARMS
        }
        for field in fields
    }
    print(
        name, primary, stats["verdict"], round(stats["change_percent"], 2), flush=True
    )
    return dict(
        case=case,
        identities=identities,
        warmup=preflight,
        rounds=observations,
        primary=primary,
        stats=stats,
        medians=diagnostics,
    )


def main():
    started = time.monotonic()
    dest = BUILDS / "results"
    dest.mkdir()
    hashes = {a: sha(BUILDS / a / "calc_flow/_native.so") for a in ARMS}
    assert len(set(hashes.values())) == 2 and __debug__
    metadata = dict(
        platform=platform.platform(),
        start=time.time(),
        load=os.getloadavg(),
        candidate=(BUILDS / "candidate.sha").read_text().strip(),
        source=(BUILDS / "base.sha").read_text().strip(),
        sha256=hashes,
        files={p: sha(HERE / p) for p in ["plan.md", "run.py", "worker.py"]},
        lock=sha(Path("Cargo.lock")),
        compiler=subprocess.check_output(["rustc", "-Vv"], text=True),
        cpu=next(
            line
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
    )
    for mode in ("timing", "memory"):
        for case in CASES:
            data = run(case, hashes, mode)
            path = dest / f"{case[0]}-{case[2]}-{mode}.json"
            if mode == "memory":
                timed = json.loads(
                    (dest / path.name.replace("memory", "timing")).read_text()
                )
                assert timed["identities"] == data["identities"]
                assert (
                    timed["rounds"][0][0]["base"]["output"]
                    == data["rounds"][0][0]["base"]["output"]
                )
            data.update(elapsed=time.monotonic() - started, load=os.getloadavg())
            path.write_text(json.dumps(data, indent=2) + "\n")
    metadata.update(elapsed=time.monotonic() - started, end_load=os.getloadavg())
    (dest / "host.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
