"""Verify the fixed pairs and emit a summary from the raw POC CSV."""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

from scripts.benchmark_suite.report import (
    ROUNDS,
    SAMPLES,
    _paired_verdict,
    checked_samples,
    linear_percentile,
    paired_round,
)


def aggregate(data, left="base", right="candidate"):
    measured = [r for r in data if int(r["pair"])]
    rows = {}
    for arm in (left, right):
        values = [r for r in measured if r["arm"] == arm]
        rounds = [
            [float(v["seconds"]) for v in values if int(v["round"]) == rnd]
            for rnd in range(1, ROUNDS + 1)
        ]
        times = checked_samples(rounds, minimum=SAMPLES)
        cores = [float(v["cpu_seconds"]) / float(v["seconds"]) for v in values]
        rows[arm] = dict(
            rounds=rounds,
            p50_ms=statistics.median(times) * 1000,
            p95_ms=linear_percentile(times, 0.95) * 1000,
            cpu_ms=statistics.median(float(v["cpu_seconds"]) for v in values) * 1000,
            cores=statistics.median(cores),
            max_rss_mib=max(int(v["peak_process_kib"]) for v in values) / 1024,
            hits=sum(int(v["parallel_hit"]) for v in values),
        )
    a, b = rows.values()
    intervals = [
        paired_round(left, right)
        for left, right in zip(a["rounds"], b["rounds"], strict=True)
    ]
    row = dict(
        case=data[0]["case"],
        threads=data[0]["threads"],
        verdict=_paired_verdict(intervals),
        change_pct=100 * (b["p50_ms"] / a["p50_ms"] - 1),
        speedup=a["p50_ms"] / b["p50_ms"],
    )
    for label, arm in zip(("base", "candidate"), (a, b), strict=True):
        for key, val in arm.items():
            if key != "rounds":
                row[label + "_" + key] = val
    for i, stats in enumerate(intervals, 1):
        for key, val in stats.items():
            row[f"r{i}_{key}"] = val
    return row


def verify(data):
    actual = [
        (int(v["round"]), int(v["pair"]), int(v["position"]), v["arm"]) for v in data
    ]
    two = data[0]["threads"] == "2"
    budget = 2 if data[0]["case"] == "sma20/cpu-2" else 4
    expected = []
    for rnd in range(ROUNDS):
        for i in range(SAMPLES + 1):
            arms = ("base", "original", "candidate") if two else ("base", "candidate")
            if (rnd + max(0, i - 1)) % 2:
                arms = arms[::-1]
            expected.extend((rnd + 1, i, k, a) for k, a in enumerate(arms))
    if actual != expected:
        raise ValueError("missing, duplicated or misordered samples")
    keys = {(v["digest"], v["batches"], v["rows"]) for v in data}
    if len(keys) != 1 or any(v["passed"] != "True" for v in data):
        raise ValueError("oracle or delivery order mismatch")
    for v in data:
        if not 0 < float(v["cpu_seconds"]) <= budget * float(v["clock_wall"]):
            raise ValueError("unexpected resource usage")


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    grouped = {}
    for v in rows:
        grouped.setdefault((v["case"], v["threads"]), []).append(v)
    for data in grouped.values():
        verify(data)
        if data[0]["threads"] == "2":
            for left, right in [
                ("base", "candidate"),
                ("base", "original"),
                ("original", "candidate"),
            ]:
                yield dict(left=left, right=right, **aggregate(data, left, right))
        else:
            yield aggregate(data)


if __name__ == "__main__":
    results = list(summarize(Path(sys.argv[1])))
    if results and results[0]["threads"] == "2":
        names = ("join", "window_sum", "sma20", "join/batch-1024", "sma20/cpu-2")
        if [(r["case"], r["threads"]) for r in results] != [
            (name, "2") for name in names for _ in range(3)
        ]:
            raise ValueError("incomplete two-worker POC")
    elif [(r["case"], r["threads"]) for r in results] != [
        ("join", "4"),
        ("window_sum", "4"),
        ("sma20", "4"),
        ("join/batch-1024", "4"),
        ("sma20", "1"),
    ]:
        raise ValueError("incomplete POC")
    output = csv.DictWriter(sys.stdout, results[0], lineterminator="\n")
    output.writeheader()
    output.writerows(results)
