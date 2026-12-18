"""Paired fresh right admission and settlement for stream ASOF."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median

from scripts.benchmark_suite.report import ROUNDS, SAMPLES, _paired_verdict
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import linear_percentile

ARMS = ("base", "candidate")
CASES = ("uniform", "skew", "capture")
CALLS = 48
TIMERS = ("admission", "first", "total")
CPU = 20


def deadline(*_):
    raise TimeoutError("measurement budget exhausted")


def request(worker, message):
    print(message, file=worker.stdin, flush=True)
    reply = worker.stdout.readline()
    if not reply:
        raise RuntimeError("worker exited")
    return reply.strip()


def memory(worker):
    keys = {"VmHWM", "VmRSS", "RssAnon"}
    status = Path(f"/proc/{worker.pid}/status").read_text().splitlines()
    return {
        name: int(value.split()[0])
        for line in status
        for name, _, value in [line.partition(":")]
        if name in keys
    }


@contextmanager
def start(binary, case):
    with subprocess.Popen(
        ["taskset", "-c", str(CPU), binary],
        env=dict(os.environ, ASOF_POSITIONS=case),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as worker:
        try:
            yield worker
            worker.stdin.close()
            if worker.wait(timeout=5):
                raise RuntimeError("worker failed")
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


def observe(worker, calls):
    admission, first, total, peak, allocated, checkpoint, size = request(
        worker, calls
    ).split()
    if not 0 < int(admission) <= float(first) * 1e9 <= int(total):
        raise ValueError("invalid timer")
    if not 0 <= int(checkpoint) <= int(total) - int(admission):
        raise ValueError("invalid checkpoint time")
    if not calls:
        if not 0 < int(peak) <= int(allocated):
            raise ValueError("invalid allocation")
        return dict(
            peak=int(peak), allocated=int(allocated), kib=memory(worker), size=int(size)
        )
    return dict(
        admission=int(admission) / calls,
        first=float(first) * 1e9 / calls,
        total=int(total) / calls,
        checkpoint=int(checkpoint) / calls,
        size=int(size),
    )


def run_round(binaries, case, iteration):
    order = ARMS[::-1] if iteration % 2 else ARMS
    allocations = {}
    for arm in order:
        with start(binaries[arm].with_name("counted"), case) as worker:
            allocations[arm] = observe(worker, 0)
    with ExitStack() as stack:
        workers = {
            arm: stack.enter_context(start(binary, case))
            for arm, binary in binaries.items()
        }
        warmup = {arm: observe(workers[arm], CALLS) for arm in order}
        samples = [
            {
                arm: observe(workers[arm], CALLS)
                for arm in (order[::-1] if i % 2 else order)
            }
            for i in range(SAMPLES)
        ]
        after = {arm: memory(worker) for arm, worker in workers.items()}
    sizes = {
        pair[arm]["size"] for pair in [allocations, warmup, *samples] for arm in ARMS
    }
    if len(sizes) != 1 or (sizes.pop() > 0) != (case == "capture"):
        raise ValueError("unexpected snapshot length")
    timers = (*TIMERS, "checkpoint") if case == "capture" else TIMERS
    return dict(
        warmup=warmup,
        allocations=allocations,
        samples=samples,
        after=after,
        intervals={
            timer: paired_round(*[[s[a][timer] for s in samples] for a in ARMS])
            for timer in timers
        },
    )


def summarize(rounds):
    result = {}
    for timer in rounds[0]["intervals"]:
        summary = {"verdict": _paired_verdict([r["intervals"][timer] for r in rounds])}
        for arm in ARMS:
            ns = [s[arm][timer] for r in rounds for s in r["samples"]]
            summary[arm] = dict(
                p50_ms=median(ns) / 1e6,
                p95_ms=linear_percentile(ns, 0.95) / 1e6,
                rows_per_s=(65536 if timer in ("admission", "checkpoint") else 69632)
                * len(ns)
                * 1e9
                / sum(ns),
            )
        result[timer] = summary
    return result


def main():
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(580)
    started = time.monotonic()
    if CPU not in os.sched_getaffinity(0):
        raise RuntimeError("CPU unavailable")
    binaries = {arm: Path("target") / arm / "probe" for arm in ARMS}
    for arm, binary in binaries.items():
        print(
            json.dumps(
                dict(
                    arm=arm,
                    source=(binary.parent / "source").read_text().strip(),
                    sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    counted_sha256=hashlib.sha256(
                        binary.with_name("counted").read_bytes()
                    ).hexdigest(),
                )
            ),
            flush=True,
        )
    for case in CASES:
        rounds = []
        for i in range(ROUNDS):
            record = run_round(binaries, case, i)
            rounds.append(record)
            print(json.dumps(dict(case=case, round=i + 1, **record)), flush=True)
        print(json.dumps(dict(case=case, **summarize(rounds))), flush=True)
    print(json.dumps(dict(seconds=time.monotonic() - started)))


if __name__ == "__main__":
    main()
