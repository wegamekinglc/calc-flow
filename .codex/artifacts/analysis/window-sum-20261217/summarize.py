"""Recompute the five comparisons and verify their reference outputs."""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

from measure import ARMS, CASES, ROUNDS, SAMPLES

from scripts.benchmark_suite.report import _paired_verdict, paired_round
from scripts.toolkit import linear_percentile


def records(root, name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]


def output_key(item):
    return item["digest"], int(item["rows"]), item["batch_rows"]


def reference(root):
    base, head = records(root, "recovery.jsonl")
    assert base["arm"] == "base" and head["arm"] == "candidate"
    assert base["prefix"] == head["prefix"] == 25920
    assert base["rows"] == head["rows"] == 5184
    assert base["digest"] == head["digest"]
    assert all(
        r["epoch"] > 0 and r["passed"] and r["max_abs_error"] == 0 for r in (base, head)
    )
    controls = records(root, "control.jsonl")
    assert len(controls) == 6
    assert all(r["passed"] and r["max_abs_error"] == 0 for r in controls)
    keys = [output_key(v) for v in controls]
    assert keys[:3] == keys[3:] and [v[1] for v in keys[:3]] == [1000000, 64, 100032]
    return dict(zip(("sum", "group", "tail"), keys[:3], strict=True))


def summary(rows, name, threads, ref):
    subset = [r for r in rows if r["case"] == name and int(r["threads"]) == threads]
    assert len(subset) == 2 * ROUNDS * (SAMPLES + 1)
    assert all(
        output_key(r) == ref
        and r["passed"] == "True"
        and float(r["max_abs_error"]) == 0
        for r in subset
    )
    intervals = []
    for rnd in range(ROUNDS):
        batch = [r for r in subset if int(r["round"]) == rnd + 1]
        for pair in range(SAMPLES + 1):
            arms = tuple(r["arm"] for r in batch if int(r["pair"]) == pair)
            assert arms == (
                ARMS[::-1] if (rnd + (pair > 0 and pair % 2 == 0)) % 2 else ARMS
            )
        intervals.append(
            paired_round(
                *[
                    [
                        float(r["seconds"])
                        for r in batch
                        if r["arm"] == arm and int(r["pair"])
                    ]
                    for arm in ARMS
                ]
            )
        )
    result = dict(case=name, threads=threads, verdict=_paired_verdict(intervals))
    for arm in ARMS:
        stats = arm_stats([r for r in subset if int(r["pair"]) and r["arm"] == arm])
        result.update({arm + "_" + key: v for key, v in stats.items()})
    for rnd, interval in enumerate(intervals, 1):
        for key in ("low", "median", "high"):
            result[f"r{rnd}_{key}"] = interval[key]
    result["change_pct"] = 100 * (result["candidate_p50"] / result["base_p50"] - 1)
    return result


def arm_stats(rows):
    def values(field):
        return [float(r[field]) for r in rows]

    return dict(
        p50=statistics.median(values("seconds")) * 1000,
        p95=linear_percentile(values("seconds"), 0.95) * 1000,
        cpu_ms=statistics.median(values("cpu_seconds")) * 1000,
        cores=statistics.median(
            float(r["cpu_seconds"]) / float(r["clock_wall"]) for r in rows
        ),
        peak_mib=max(values("peak_process_kib")) / 1024,
        max_peak_growth_mib=max(
            int(r["peak_process_kib"]) - int(r["ready_peak_kib"]) for r in rows
        )
        / 1024,
        wm_ms=statistics.median(values("wm_us")) / 1000,
        sink_ms=statistics.median(values("sink_us")) / 1000,
    )


def main(root):
    if not __debug__:
        raise RuntimeError("run without -O to enable integrity checks")
    controls = reference(root)
    with (root / "samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == len(CASES) * 2 * ROUNDS * (SAMPLES + 1)
    results = [
        summary(samples, name, t, controls["sum" if name == "shards" else name])
        for name, t in CASES
    ]
    writer = csv.DictWriter(sys.stdout, results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
