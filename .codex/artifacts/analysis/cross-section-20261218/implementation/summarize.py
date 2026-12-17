"""Verify all pairs and compute the same intervals and verdicts as CI."""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

from measure import ARMS, ROUNDS, SAMPLES

from scripts.benchmark_suite.report import comparison
from scripts.toolkit import linear_percentile

root = Path(sys.argv[1])
name = root.name
rows = list(csv.DictReader((root / "samples.csv").open()))
order = name in ("disordered", "canonical")
n = 1280000 if order else 64000 if name == "rank" else 10000000
if len(rows) != 2 * ROUNDS * (SAMPLES + 1):
    raise ValueError("incomplete sample set")
output = {(r["digest"], int(r["rows"]), r["batch_rows"]) for r in rows}
if (
    len(output) != 1
    or next(iter(output))[1] != n
    or any(r["passed"] != "True" for r in rows)
):
    raise ValueError("output mismatch")
case = dict(
    id=name,
    family="cross-section-order"
    if order
    else "report-operators"
    if name == "rank"
    else "engines",
    rows=n,
    correctness=True,
    comparison="interleaved",
    baseline=[],
    candidate=[],
    evidence=[],
)
for rnd in range(ROUNDS):
    batch = [r for r in rows if int(r["round"]) == rnd + 1]
    for pair in range(SAMPLES + 1):
        arms = tuple(r["arm"] for r in batch if int(r["pair"]) == pair)
        if arms != (ARMS[::-1] if (rnd + (pair > 0 and pair % 2 == 0)) % 2 else ARMS):
            raise ValueError("bad pair order")
    samples = {}
    for arm, side in zip(ARMS, ("baseline", "candidate"), strict=True):
        subset = [r for r in batch if r["arm"] == arm and int(r["pair"])]
        case[side].append([float(r["seconds"]) for r in subset])
        if order:
            samples[side] = [
                dict(
                    seconds=float(r["seconds"]),
                    source_batches=int(r["source_batches"]),
                    rss_peak_bytes=int(r["rss_peak_bytes"]),
                    rss_before_bytes=int(r["rss_before_bytes"]),
                    correctness=dict(rows=n, passed=True, output_sha256=r["digest"]),
                )
                for r in subset
            ]
    case["evidence"].append(dict(samples=samples))
result = comparison(case)
result.update(
    case=name,
    output=next(iter(output)),
    base_p95=linear_percentile(sum(case["baseline"], []), 0.95),
)
if not order:
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm and int(r["pair"])]
        result[arm] = dict(
            cpu_ms=statistics.median(float(r["cpu_seconds"]) for r in subset) * 1000,
            peak_mib=max(int(r["peak_process_kib"]) for r in subset) / 1024,
            op_ms=statistics.median(int(r["operator_us"]) for r in subset) / 1000,
            data_ms=statistics.median(
                int(r["operator_us"]) - int(r["wm_us"]) for r in subset
            )
            / 1000,
            wm_ms=statistics.median(int(r["wm_us"]) for r in subset) / 1000,
            sink_ms=statistics.median(int(r["sink_us"]) for r in subset) / 1000,
        )
print(json.dumps(result, allow_nan=False))
if order:
    from scripts.benchmark_suite.report import _rss_budget_errors

    if (
        _rss_budget_errors({"order": result["rss"]})
        or result["rss"]["verdict"] == "regression"
    ):
        raise ValueError("RSS gate failed")
