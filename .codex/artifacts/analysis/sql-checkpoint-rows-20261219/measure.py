"""Use the interval Join paired driver to check keyed checkpoint snapshots."""

from __future__ import annotations

import hashlib
import json
import runpy
import signal
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median

from scripts.benchmark_suite.report import ROUNDS, SAMPLES, _paired_verdict
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import linear_percentile

root = Path(__file__).resolve().parent.parent
driver = runpy.run_path(str(root / "interval-join-memory-20261218" / "measure.py"))
ARMS = ("base", "candidate")


def observe(worker, calls, expected):
    nanos, peak, allocated, snapshot, recovery = driver["request"](
        worker, calls
    ).split()
    if expected.setdefault("hashes", (snapshot, recovery)) != (snapshot, recovery):
        raise ValueError("inconsistent checkpoint or recovery")
    if calls:
        if int(nanos) <= 0:
            raise ValueError("invalid duration")
        return int(nanos) / calls / 1e6
    if not 0 < int(peak) <= int(allocated):
        raise ValueError("invalid caller-thread allocations")
    return dict(
        peak=int(peak),
        allocated=int(allocated),
        snapshot=snapshot,
        recovery=recovery,
        kib=driver["memory"](worker),
    )


def run_round(case, iteration):
    expected = {}
    order = ARMS[::-1] if iteration % 2 else ARMS
    allocations = {}
    for arm in order:
        with driver["start"](Path("target") / arm / "counted", case) as worker:
            allocations[arm] = observe(worker, 0, expected)
    with ExitStack() as stack:
        workers = {
            arm: stack.enter_context(
                driver["start"](Path("target") / arm / "probe", case)
            )
            for arm in order
        }
        warmup = {arm: observe(workers[arm], 4, expected) for arm in order}
        samples = [
            {
                arm: observe(workers[arm], 4, expected)
                for arm in (order[::-1] if i % 2 else order)
            }
            for i in range(SAMPLES)
        ]
        after = {arm: driver["memory"](workers[arm]) for arm in ARMS}
    return dict(
        warmup=warmup,
        allocations=allocations,
        samples=samples,
        after=after,
        interval=paired_round(*[[p[a] for p in samples] for a in ARMS]),
    )


def main():
    signal.signal(signal.SIGALRM, driver["deadline"])
    signal.alarm(210)
    started = time.monotonic()
    for arm in ARMS:
        root = Path("target") / arm
        hashes = {
            k: hashlib.sha256((root / k).read_bytes()).hexdigest()
            for k in ("probe", "counted")
        }
        print(
            json.dumps(
                dict(arm=arm, source=(root / "source").read_text().strip(), **hashes)
            ),
            flush=True,
        )
    for case in ("full", "delta"):
        rounds = []
        for i in range(ROUNDS):
            data = run_round(case, i)
            rounds.append(data)
            print(json.dumps(dict(case=case, round=i + 1, **data)), flush=True)
        result = dict(
            case=case, verdict=_paired_verdict([r["interval"] for r in rounds])
        )
        for arm in ARMS:
            ms = [p[arm] for r in rounds for p in r["samples"]]
            result[arm] = dict(
                p50=median(ms),
                p95=linear_percentile(ms, 0.95),
                captures_s=1000 / mean(ms),
            )
        print(json.dumps(result), flush=True)
    print(json.dumps(dict(seconds=time.monotonic() - started)))


if __name__ == "__main__":
    main()
