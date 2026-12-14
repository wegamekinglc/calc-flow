"""Verify the fixed pairs and emit a summary from the raw rolling CSV."""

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


def aggregate(data):
    measured = [r for r in data if int(r["pair"])]
    rows = {}
    for arm in ("base", "candidate"):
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
    budget = 2 if data[0]["case"] == "sma20/cpu-2" else 4
    expected = []
    for rnd in range(ROUNDS):
        for i in range(SAMPLES + 1):
            arms = ("base", "candidate")
            if (rnd + max(0, i - 1)) % 2:
                arms = arms[::-1]
            expected.extend((rnd + 1, i, k, a) for k, a in enumerate(arms))
    if actual != expected:
        raise ValueError("missing, duplicated or misordered samples")
    keys = {(v["digest"], v["batches"], v["rows"]) for v in data}
    if len(keys) != 1 or any(v["passed"] != "True" for v in data):
        raise ValueError("oracle or delivery order mismatch")
    for v in data:
        expected = (
            v["arm"] == "candidate"
            and v["threads"] != "1"
            and not v["case"].endswith("/small")
        )
        if (
            int(v["rolling_lanes"]),
            int(v["parallel_rows"]),
            int(v["parallel_hit"]),
        ) != ((int(v["threads"]), 999_936, 1) if expected else (0, 0, 0)):
            raise ValueError("unexpected dispatch")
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
        yield aggregate(data)


if __name__ == "__main__":
    results = list(summarize(Path(sys.argv[1])))
    if [(r["case"], r["threads"]) for r in results] != [
        ("sma20", "1"),
        ("sma20", "2"),
        ("sma20", "4"),
        ("sma20/cpu-2", "2"),
        ("sma20/small", "4"),
    ]:
        raise ValueError("incomplete comparison")
    output = csv.DictWriter(sys.stdout, results[0], lineterminator="\n")
    output.writeheader()
    output.writerows(results)
