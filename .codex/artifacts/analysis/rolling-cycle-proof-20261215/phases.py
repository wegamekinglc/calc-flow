"""Reuse the rolling pair checks for two deliveries and two stage counters."""

from __future__ import annotations

import csv
import sys
from itertools import groupby
from pathlib import Path

from summarize import aggregate, verify


def durations(row: dict[str, str]) -> dict[str, int]:
    start, first, end = (
        int(row[k]) for k in ("started_ns", "first_done_ns", "ended_ns")
    )
    if not start < first < end or round(float(row["seconds"]) * 1e9) != end - start:
        raise ValueError("inconsistent batch clocks")
    numeric = int(row["numeric_ns"])
    arrow = int(row["arrow_ns"])
    return {
        "first": first - start,
        "next": end - first,
        "numeric": numeric,
        "arrow": arrow,
        # Exploratory remainder. This includes routing, delivery and other work.
        "outside": end - start - numeric - arrow,
    }


def main() -> None:
    with Path(sys.argv[1]).open() as source:
        rows = list(csv.DictReader(source))
    results = []
    for (name, threads), group in groupby(rows, lambda r: (r["case"], r["threads"])):
        samples = list(group)
        verify(samples)
        intervals = [durations(row) for row in samples]
        for stage in intervals[0]:
            times = [
                dict(row, seconds=clock[stage] / 1e9)
                for row, clock in zip(samples, intervals, strict=True)
            ]
            stats = aggregate(times)
            # Resource counters refer to the whole job, never to these intervals.
            result = {
                key: value
                for key, value in stats.items()
                if key not in ("case", "threads")
                and not key.endswith(("_cores", "_cpu_ms", "_hits", "_rss_mib"))
            }
            results.append(dict(case=name, threads=threads, stage=stage, **result))
    output = csv.DictWriter(sys.stdout, results[0], lineterminator="\n")
    output.writeheader()
    output.writerows(results)


if __name__ == "__main__":
    main()
