"""Compare deferred interval Join plans and delivery with a checked consumer."""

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
CASES = ("fast", "tight", "slow", "multi")
CALLS = 24
TIMERS = ("first", "total")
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
        env=dict(os.environ, JOIN_CASE=case),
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
    first, total, peak, allocated, wait = map(int, request(worker, calls).split())
    if not 0 < first <= total or not 0 <= wait <= total - first:
        raise ValueError("invalid timer")
    if not calls:
        if not 0 < peak <= allocated:
            raise ValueError("invalid allocation")
        return dict(peak=peak, allocated=allocated, kib=memory(worker))
    return dict(first=first / calls, total=total / calls, wait=wait / calls)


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
    if any(
        (pair[arm]["wait"] > 0) != (case == "slow")
        for pair in [warmup, *samples]
        for arm in ARMS
    ):
        raise ValueError("unexpected collector wait")
    return dict(
        warmup=warmup,
        allocations=allocations,
        samples=samples,
        after=after,
        intervals={
            timer: paired_round(*[[s[a][timer] for s in samples] for a in ARMS])
            for timer in TIMERS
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
            )
            if timer == "total":
                summary[arm]["output_rows_per_s"] = 262144 * len(ns) * 1e9 / sum(ns)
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
