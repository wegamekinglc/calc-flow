"""Paired, caller-thread measurements for private stream SQL history."""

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
CASES = {"on": 8192, "off": 8192, "fallback": 16384, "active": 4096, "filtered": 4096}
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


def history(worker):
    length, vector, plans = map(int, request(worker, 0).split())
    return dict(
        entries=length, vector_bytes=vector, plan_bytes=plans, kib=memory(worker)
    )


@contextmanager
def start(binary, case):
    with subprocess.Popen(
        ["taskset", "-c", str(CPU), binary, case],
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


def measure_pair(workers, order, count):
    result = {}
    for arm in order:
        elapsed, first = map(int, request(workers[arm], count).split())
        if not 0 < first <= elapsed:
            raise ValueError("invalid timer")
        result[arm] = dict(ns=elapsed, first_ns=first)
    return result


def run_round(binaries, case, iteration):
    with ExitStack() as stack:
        workers = {
            arm: stack.enter_context(start(binary, case))
            for arm, binary in binaries.items()
        }
        size = CASES[case]
        order = ARMS[::-1] if iteration % 2 else ARMS
        warmup = measure_pair(workers, order, size)
        before = {arm: history(worker) for arm, worker in workers.items()}
        samples = [
            measure_pair(workers, order[::-1] if i % 2 else order, size)
            for i in range(SAMPLES)
        ]
        after = {arm: history(worker) for arm, worker in workers.items()}
        released = {}
        for arm, worker in workers.items():
            if request(worker, "drop") != "released":
                raise RuntimeError("failed to release operator")
            released[arm] = memory(worker)
    return dict(
        warmup=warmup,
        before=before,
        samples=samples,
        after=after,
        released_kib=released,
        interval=paired_round(*[[s[a]["ns"] for s in samples] for a in ARMS]),
    )


def summarize(case, rounds):
    result = {"verdict": _paired_verdict([r["interval"] for r in rounds])}
    for arm in ARMS:
        values = [s[arm] for r in rounds for s in r["samples"]]
        ns = [v["ns"] for v in values]
        result[arm] = dict(
            p50_ms=median(ns) / 1e6,
            p95_ms=linear_percentile(ns, 0.95) / 1e6,
            updates_per_s=CASES[case] * len(ns) * 1e9 / sum(ns),
            first_p50_us=median(v["first_ns"] for v in values) / 1e3,
        )
    return result


def main():
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(590)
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
                )
            ),
            flush=True,
        )
    for case, count in CASES.items():
        rounds = []
        for i in range(ROUNDS):
            record = run_round(binaries, case, i)
            rounds.append(record)
            print(json.dumps(dict(case=case, round=i + 1, **record)), flush=True)
            for key, factor in (("before", 1), ("after", 1 + SAMPLES)):
                if record[key]["base"]["entries"] != count * factor:
                    raise RuntimeError("missing baseline queries")
                if record[key]["candidate"]["entries"]:
                    raise RuntimeError("candidate retained query history")
        print(json.dumps(dict(case=case, **summarize(case, rounds))), flush=True)
    print(json.dumps(dict(seconds=time.monotonic() - started)))


if __name__ == "__main__":
    main()
