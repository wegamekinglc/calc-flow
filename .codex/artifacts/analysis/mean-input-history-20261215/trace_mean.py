"""Validate the two-batch Linux SMA20 traces and emit critical path timings."""

from __future__ import annotations

import csv
import json
import sys
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

from summarize import verify


class Point(NamedTuple):
    wall: int
    cpu: int
    minor: int
    major: int
    preemptions: int
    yields: int
    thread: str


def ordered(*points: Point) -> None:
    if any(a.wall > b.wall for a, b in zip(points, points[1:])):
        raise ValueError("non-monotonic events")


def local(*points: Point) -> None:
    ordered(*points)
    for a, b in zip(points, points[1:]):
        if a.thread != b.thread or any(x > y for x, y in zip(a[1:6], b[1:6])):
            raise ValueError("inconsistent thread counters")


def memory(before, after, start, stop):
    fields = {}
    for name, point, target in (("before", before, start), ("after", after, stop)):
        if point is None:
            fields[f"{name}_kib"] = fields[f"{name}_gap_ns"] = None
            continue
        a, b, kib = point
        gap = target - a if name == "before" else b - target
        if not 0 <= b - a <= gap <= 500_000 or kib <= 0:
            raise ValueError("bad RSS observation")
        fields[f"{name}_kib"] = kib
        fields[f"{name}_gap_ns"] = gap
    return fields


def critical(events, jobs, anon):
    split, dispatch, resume, merge, merged, done = events
    local(split, dispatch)
    local(resume, merge, merged, done)
    for queued, dequeued, begin, end in jobs:
        ordered(dispatch, queued, dequeued, begin, end, resume)
        local(dequeued, begin, end)
    queued, dequeued, begin, end = max(jobs, key=lambda job: job[3].wall)
    peak = max(
        sum(start.wall <= at.wall < stop.wall for _, _, start, stop in jobs)
        for _, _, at, _ in jobs
    )
    elapsed = end.wall - begin.wall
    cpu = end.cpu - begin.cpu
    return dict(
        numeric_ns=resume.wall - split.wall,
        prepare_ns=dispatch.wall - split.wall,
        submit_ns=queued.wall - dispatch.wall,
        queue_ns=dequeued.wall - queued.wall,
        launch_ns=begin.wall - dequeued.wall,
        worker_ns=elapsed,
        cpu_ns=cpu,
        residual_ns=elapsed - cpu,
        preemptions=end.preemptions - begin.preemptions,
        yields=end.yields - begin.yields,
        resume_ns=resume.wall - end.wall,
        merge_ns=merged.wall - merge.wall,
        merge_cpu_ns=merged.cpu - merge.cpu,
        merge_faults=merged.minor - merge.minor,
        install_ns=done.wall - merged.wall,
        worker_cpu_total_ns=sum(e.cpu - b.cpu for _, _, b, e in jobs),
        worker_faults=sum(e.minor - b.minor for _, _, b, e in jobs),
        peak_callbacks=peak,
        workers=len({b.thread for _, _, b, _ in jobs}),
        **memory(*anon, merge.wall, merged.wall),
    )


def batch_rows(row):
    if not row.get("trace"):
        raise ValueError("missing worker trace")
    trace = json.loads(row["trace"])
    anon = json.loads(row["anon"])
    tags = ("split", "dispatch", "resumed", "merge", "merged", "installed")
    checkpoints = [(tag, Point(*p)) for tag, key, *p in trace if not key]
    if len(anon) != 4 or tuple(tag for tag, _ in checkpoints) != tags * 2:
        raise ValueError("missing batch boundaries")
    tasks = {(tag, key): Point(*p) for tag, key, *p in trace if key}
    ids = {key for tag, key in tasks if tag == "queued"}
    if len(trace) != len(checkpoints) + len(tasks) or len(tasks) != 4 * len(ids):
        raise ValueError("duplicate or incomplete tasks")
    jobs = [
        [tasks[tag, key] for tag in ("queued", "dequeued", "start", "end")]
        for key in sorted(ids)
    ]
    bounds = [int(row[k]) for k in ("started_ns", "first_done_ns", "ended_ns")]
    if round(float(row["seconds"]) * 1e9) != bounds[2] - bounds[0]:
        raise ValueError("incorrect delivery clock")
    result = []
    for i in range(2):
        events = [p for _, p in checkpoints[i * 6 : (i + 1) * 6]]
        if not bounds[i] <= events[0].wall < events[-1].wall <= bounds[i + 1]:
            raise ValueError("trace outside delivery")
        current = [
            job for job in jobs if events[1].wall <= job[0].wall <= events[2].wall
        ]
        if len(current) != int(row["threads"]):
            raise ValueError("wrong number of callbacks")
        metrics = critical(events, current, anon[i * 2 : i * 2 + 2])
        result.append(
            dict(batch=i + 1, delivery_ns=bounds[i + 1] - bounds[i], **metrics)
        )
    # Non-numeric cleanup can submit more tickets after the second installation.
    if sum(job[0].wall <= checkpoints[-1][1].wall for job in jobs) != 2 * int(
        row["threads"]
    ):
        raise ValueError("unexpected extra work during delivery")
    if sum(r["numeric_ns"] for r in result) > int(row["numeric_ns"]):
        raise ValueError("numeric stage too short")
    return result


def main():
    with Path(sys.argv[1]).open() as stream:
        data = list(csv.DictReader(stream))
    results = []
    keys = ("threads", "round", "pair", "position", "arm")
    for _, group in groupby(data, lambda r: r["threads"]):
        samples = list(group)
        verify(samples)
        for row in samples:
            identity = {k: row[k] for k in keys}
            results.extend({**identity, **metrics} for metrics in batch_rows(row))
    if [r["threads"] for r in data] != ["2"] * 44 + ["4"] * 44:
        raise ValueError("incomplete worker experiment")
    writer = csv.DictWriter(sys.stdout, results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
