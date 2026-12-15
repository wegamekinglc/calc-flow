"""Validate the two-batch Linux SMA20 traces and emit critical path timings."""

from __future__ import annotations

import csv
import json
import sys
from collections import deque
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


def record_wait(tag, thread, wall, waiting, returned):
    if tag == "waiting":
        if thread in waiting:
            raise ValueError("duplicate wait entry")
        waiting[thread] = wall
        return
    if thread not in waiting or wall < waiting[thread]:
        raise ValueError("unmatched return from wait")
    returned[thread, waiting.pop(thread)] = wall


def pool_snapshots(trace):
    """Record the last observed state while each queue operation holds its lock."""
    workers = set()
    waiting = {}
    returned = {}
    snapshots = {}
    for tag, key, wall, *_, thread in trace:
        if tag == "online":
            if thread in workers:
                raise ValueError("duplicate worker")
            workers.add(thread)
        elif tag in ("waiting", "awake"):
            if thread not in workers:
                raise ValueError("unknown worker")
            record_wait(tag, thread, wall, waiting, returned)
        elif tag in ("queued", "dequeued"):
            snapshots[tag, key] = (frozenset(workers), dict(waiting))
    if len(workers) != 4 or not returned or waiting:
        raise ValueError("missing pool or wait observations")
    return snapshots, returned


def dispatch_counts(jobs, snapshots, returned, drained):
    """Match the workers waiting at first enqueue through the last dequeue."""
    first, last = jobs[0], jobs[-1]
    active, before = snapshots["queued", first]
    ready, after = snapshots["queued", last]
    _, remaining = snapshots["dequeued", last]
    delays = [
        returned[tid, enter] - drained
        for tid, enter in before.items()
        if remaining.get(tid) == enter
    ]
    if any(delay < 0 for delay in delays):
        raise ValueError("wait ended before last dequeue")
    return dict(
        online_first=len(active),
        online_last=len(ready),
        waiting_first=len(before),
        waiting_last=len(after),
        pending_at_drain=len(delays),
        last_return_ns=max(delays, default=None),
    )


def handoffs(trace, arm):
    """Check offers under the queue mutex against the FIFO and wait events."""
    queue = deque()
    waiting = set()
    completed = set()
    offers = []
    for tag, key, wall, *_, thread in trace:
        if tag == "queued":
            queue.append(key)
        elif tag == "dequeued":
            if not queue or key != queue.popleft():
                raise ValueError("dequeue out of order")
            completed.discard(thread)
        elif tag == "waiting":
            waiting.add(thread)
            completed.discard(thread)
        elif tag == "awake":
            waiting.discard(thread)
        elif tag == "end":
            completed.add(thread)
        elif tag == "offer":
            if (
                arm != "candidate"
                or thread not in completed
                or not queue
                or queue[0] != key
                or len(queue) > len(waiting)
            ):
                raise ValueError("invalid handoff")
            completed.remove(thread)
            offers.append((key, wall, thread, frozenset(waiting)))
    if queue:
        raise ValueError("undrained queue")
    return offers


def handoff_counts(offers, current, jobs):
    same = peers = waiters = 0
    before = after = None
    for key, wall, thread, waiting in offers:
        if key not in current:
            continue
        queued, taken = jobs[key][:2]
        if not queued.wall <= wall <= taken.wall:
            raise ValueError("handoff outside queue interval")
        if before is None:
            before = wall - queued.wall
            after = taken.wall - wall
        same += taken.thread == thread
        peers += taken.thread != thread
        waiters += taken.thread in waiting
    return dict(
        offers=same + peers,
        reclaimed=same,
        by_peer=peers,
        by_waiter=waiters,
        first_offer_ns=before,
        pickup_ns=after,
    )


def batch_rows(row):
    if not row.get("trace"):
        raise ValueError("missing worker trace")
    trace = json.loads(row["trace"])
    snapshots, returned = pool_snapshots(trace)
    offers = handoffs(trace, row["arm"])
    trace = [
        item for item in trace if item[0] not in ("online", "waiting", "awake", "offer")
    ]
    anon = json.loads(row["anon"])
    tags = ("split", "dispatch", "resumed", "merge", "merged", "installed")
    checkpoints = [(tag, Point(*p)) for tag, key, *p in trace if not key]
    if len(anon) != 4 or tuple(tag for tag, _ in checkpoints) != tags * 2:
        raise ValueError("missing batch boundaries")
    tasks = {(tag, key): Point(*p) for tag, key, *p in trace if key}
    ids = {key for tag, key in tasks if tag == "queued"}
    if len(trace) != len(checkpoints) + len(tasks) or len(tasks) != 4 * len(ids):
        raise ValueError("duplicate or incomplete tasks")
    jobs = {
        key: [tasks[tag, key] for tag in ("queued", "dequeued", "start", "end")]
        for key in sorted(ids)
    }
    bounds = [int(row[k]) for k in ("started_ns", "first_done_ns", "ended_ns")]
    if round(float(row["seconds"]) * 1e9) != bounds[2] - bounds[0]:
        raise ValueError("incorrect delivery clock")
    result = []
    for i in range(2):
        events = [p for _, p in checkpoints[i * 6 : (i + 1) * 6]]
        if not bounds[i] <= events[0].wall < events[-1].wall <= bounds[i + 1]:
            raise ValueError("trace outside delivery")
        current = [
            key
            for key, job in jobs.items()
            if events[1].wall <= job[0].wall <= events[2].wall
        ]
        if len(current) != int(row["threads"]):
            raise ValueError("wrong number of callbacks")
        ordered(*(jobs[k][0] for k in current))
        ordered(*(jobs[k][1] for k in current))
        metrics = critical(events, [jobs[k] for k in current], anon[i * 2 : i * 2 + 2])
        metrics.update(
            dispatch_counts(current, snapshots, returned, jobs[current[-1]][1].wall)
        )
        metrics.update(handoff_counts(offers, current, jobs))
        result.append(
            dict(batch=i + 1, delivery_ns=bounds[i + 1] - bounds[i], **metrics)
        )
    # Non-numeric cleanup can submit more tickets after the second installation.
    if sum(job[0].wall <= checkpoints[-1][1].wall for job in jobs.values()) != 2 * int(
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
