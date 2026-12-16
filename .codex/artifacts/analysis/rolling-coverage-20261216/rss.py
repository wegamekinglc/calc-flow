"""Attribute the process high-water difference in the #975 all_true20 workload."""

from __future__ import annotations

import csv
import io
import re
import resource
import sys
from collections import Counter
from pathlib import Path

import measure


def snapshot(arm, pair, stage, native):
    totals = Counter()
    for line in Path("/proc/self/smaps").read_text().splitlines():
        if re.match("^[0-9a-f]+-", line):
            extension = line.endswith(native)
            file_backed = "/" in line
            executable = "x" in line.split()[1]
        elif line.startswith("Rss:"):
            category = "other_file" if file_backed else "anonymous"
            if extension:
                category = "native_code" if executable else "native_data"
            totals[category] += int(line.split()[1])
        elif line.startswith("Anonymous:"):
            totals["anon_pages"] += int(line.split()[1])
    return dict(
        pair=pair,
        arm=arm,
        stage=stage,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rss=sum(totals.values()) - totals["anon_pages"],
        **totals,
    )


def profile(arm, pair):
    import calc_flow._native

    native = str(Path(calc_flow._native.__file__).resolve())
    samples = [snapshot(arm, pair, "imports", native)]
    workload, validate = measure.workload, measure.validate
    requests = 0

    def prepare(name):
        result = workload(name)
        samples.append(snapshot(arm, pair, "fixture", native))
        return result

    def check(table, expected):
        nonlocal requests
        result = validate(table, expected)
        if requests in (0, 10):
            stage = "warmup" if not requests else "end"
            samples.append(snapshot(arm, pair, stage, native))
        requests += 1
        return result

    measure.workload = prepare
    measure.validate = check
    sys.stdin = io.StringIO("sample\n" * 11 + "stop\n")
    measure.worker(arm, "all_true20-2", 2)
    if requests != 11:
        raise ValueError("missing requests")
    with Path(sys.argv[3]).open("x", newline="") as output:
        fields = sorted(samples[0])
        writer = csv.DictWriter(output, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)


if __name__ == "__main__":
    profile(sys.argv[1], int(sys.argv[2]))
