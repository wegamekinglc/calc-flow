"""Pair local publication and retry using the existing process driver."""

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
EXPECTED = hashlib.sha256(b"\xa5" * (4 * 1024 * 1024)).hexdigest()


def observe(worker, calls):
    ns, digest = driver["request"](worker, calls).split()
    if digest != EXPECTED or int(ns) <= 0:
        raise ValueError("bad restored bytes or clock")
    return int(ns) / calls / 1e6


def run_round(case, iteration):
    order = ARMS[::-1] if iteration % 2 else ARMS
    calls = 8 if case == "publish" else 24
    with ExitStack() as stack:
        workers = {
            arm: stack.enter_context(
                driver["start"](Path("target") / arm / "probe", case)
            )
            for arm in order
        }
        warmup = {arm: observe(workers[arm], calls) for arm in order}
        samples = [
            {
                arm: observe(workers[arm], calls)
                for arm in (order[::-1] if i % 2 else order)
            }
            for i in range(SAMPLES)
        ]
        after = {arm: driver["memory"](workers[arm]) for arm in ARMS}
    return dict(
        warmup=warmup,
        samples=samples,
        after=after,
        interval=paired_round(*[[p[a] for p in samples] for a in ARMS]),
    )


def main():
    signal.signal(signal.SIGALRM, driver["deadline"])
    signal.alarm(210)
    started = time.monotonic()
    for arm in ARMS:
        folder = Path("target") / arm
        print(
            json.dumps(
                dict(
                    arm=arm,
                    source=(folder / "source").read_text().strip(),
                    probe=hashlib.sha256((folder / "probe").read_bytes()).hexdigest(),
                )
            ),
            flush=True,
        )
    for case in ("publish", "retry"):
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
                operations_s=1000 / mean(ms),
            )
        print(json.dumps(result), flush=True)
    print(json.dumps(dict(seconds=time.monotonic() - started)))


if __name__ == "__main__":
    main()
