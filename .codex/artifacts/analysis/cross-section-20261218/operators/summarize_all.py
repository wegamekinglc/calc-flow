"""Recompute all paired decisions from the single-operator CSV."""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

from implementation.measure import ARMS
from measure_all import OPERATORS, specification

from scripts.benchmark_suite.report import ROUNDS, SAMPLES, comparison
from scripts.toolkit import linear_percentile


def checked_rows(name, records, spec):
    rows = sorted(
        (r for r in records if r["case"] == name),
        key=lambda r: (int(r["round"]), int(r["pair"]), int(r["position"])),
    )
    if len(rows) != ROUNDS * (SAMPLES + 1) * 2:
        raise ValueError(f"incomplete case {name}")
    if any(
        r["passed"] != "True"
        or int(r["rows"]) != spec["rows"]
        or int(r["threads"]) != 4
        for r in rows
    ):
        raise ValueError(f"invalid observation {name}")
    if len({(r["digest"], r["batch_rows"], r["values"]) for r in rows}) != 1:
        raise ValueError(f"inconsistent outputs {name}")
    for rnd in range(ROUNDS):
        for pair in range(SAMPLES + 1):
            arms = [
                (int(r["position"]), r["arm"])
                for r in rows
                if int(r["round"]) == rnd + 1 and int(r["pair"]) == pair
            ]
            order = ARMS if (rnd == 0) == (pair == 0 or pair % 2 == 1) else ARMS[::-1]
            if arms != list(enumerate(order)):
                raise ValueError(f"invalid pair order {name} {rnd} {pair}")
    return rows


def summarize(name, records):
    spec = specification(name)
    rows = checked_rows(name, records, spec)
    report = {"operator": spec["scenario"], "mode": name.split("-")[0]}
    case = dict(spec, correctness=True, comparison="interleaved")
    for arm, side in zip(ARMS, ("baseline", "candidate"), strict=True):
        subset = [r for r in rows if r["arm"] == arm and int(r["pair"]) > 0]
        case[side] = [
            [float(r["seconds"]) for r in subset if int(r["round"]) == rnd]
            for rnd in (1, 2)
        ]
        secs = [float(r["seconds"]) for r in subset]
        report[arm + "_p50_ms"] = statistics.median(secs) * 1000
        report[arm + "_p95_ms"] = linear_percentile(secs, 0.95) * 1000
        report[arm + "_cpu_ms"] = (
            statistics.median(float(r["cpu_seconds"]) for r in subset) * 1000
        )
        report[arm + "_peak_mib"] = (
            max(int(r["peak_process_kib"]) for r in subset) / 1024
        )
        for key in ("operator_us", "wm_us", "sink_us", "blocked_us"):
            report[arm + "_" + key.replace("_us", "_ms")] = (
                statistics.median(int(r[key]) for r in subset) / 1000
                if subset[0][key]
                else ""
            )
    result = comparison(case)
    report.update(change_percent=result["change_percent"], verdict=result["verdict"])
    for rnd, interval in enumerate(result["round_intervals"], 1):
        for k in ("median", "low", "high", "coverage"):
            report[f"r{rnd}_{k}"] = interval[k]
    return report


def main(path):
    with path.open() as data:
        records = list(csv.DictReader(data))
    if len(records) != len(OPERATORS) * 2 * ROUNDS * 2 * (SAMPLES + 1):
        raise ValueError("expected all 24 cases")
    for operator in OPERATORS:
        if (
            len({r["values"] for r in records if r["case"].split("-")[1] == operator})
            != 1
        ):
            raise ValueError(f"batch and stream differ for {operator}")
    reports = [
        summarize(mode + "-" + operator, records)
        for operator in OPERATORS
        for mode in ("batch", "stream")
    ]
    writer = csv.DictWriter(sys.stdout, reports[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(reports)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
