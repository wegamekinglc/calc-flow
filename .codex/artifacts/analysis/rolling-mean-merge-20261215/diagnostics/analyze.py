"""Reconstruct the last-finishing lane of one instrumented SMA20 job."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import NamedTuple


class Point(NamedTuple):
    wall: int
    cpu: int
    minor: int
    major: int
    preemptions: int
    yields: int
    thread: str


def ordered(*events: Point) -> None:
    if any(b.wall < a.wall for a, b in zip(events, events[1:])):
        raise ValueError("time moved backwards")


def local(*events: Point) -> None:
    ordered(*events)
    if len({p.thread for p in events}) != 1:
        raise ValueError("cannot subtract clocks from different threads")
    for a, b in zip(events, events[1:]):
        if any(x > y for x, y in zip(a[1:6], b[1:6])):
            raise ValueError("thread counter moved backwards")


def breakdown(raw: str, lanes: int) -> dict[str, int]:
    trace = json.loads(raw)
    points = {(name, key): Point(*fields) for name, key, *fields in trace}
    ids = {key for name, key in points if name == "queued"}
    if len(points) != len(trace) or len(trace) != 8 + 2 * lanes + 4 * len(ids):
        raise ValueError("incomplete or repeated events")
    try:
        # The same pool also accepts work after the output has been installed.
        cutoff = points["installed", 0]
        later = {key for key in ids if points["queued", key].wall > cutoff.wall}
        for key in later:
            ordered(cutoff, points["queued", key], points["dequeued", key])
            local(points["dequeued", key], points["start", key], points["end", key])
        if len(ids - later) != lanes:
            raise ValueError("unexpected number of rolling tasks")
        return dict(phases(points, ids - later), other_jobs=len(later))
    except KeyError as exc:
        raise ValueError("missing event") from exc


def phases(points: dict[tuple[str, int], Point], ids: set[int]) -> dict[str, int]:
    split, reserve, allocated, dispatch, resumed, merge, merged, installed = [
        points[name, 0]
        for name in [
            "split",
            "reserve",
            "allocated",
            "dispatch",
            "resumed",
            "merge",
            "merged",
            "installed",
        ]
    ]
    local(split, reserve, allocated, dispatch)
    local(resumed, merge, merged, installed)
    private_ns = 0
    previous = split
    for i in range(len(ids)):
        start, stop = points["private", i], points["reserved", i]
        local(previous, start, stop, reserve)
        private_ns += stop.wall - start.wall
        previous = stop

    workers = []
    for key in ids:
        queued, dequeued, begin, end = [
            points[name, key] for name in ("queued", "dequeued", "start", "end")
        ]
        ordered(dispatch, queued, dequeued, begin, end, resumed)
        local(dequeued, begin, end)
        workers.append((queued, dequeued, begin, end))

    first_end = min(w[3].wall for w in workers)
    # Count half-open time intervals. A descheduled worker can still be in a callback.
    peak = max(
        sum(start.wall <= at.wall < stop.wall for _, _, start, stop in workers)
        for _, _, at, _ in workers
    )
    queued, dequeued, begin, end = max(workers, key=lambda w: w[3].wall)
    return {
        "split_ns": reserve.wall - split.wall,
        "private_ns": private_ns,
        "reserve_ns": allocated.wall - reserve.wall,
        "touch_ns": dispatch.wall - allocated.wall,
        "submit_ns": queued.wall - dispatch.wall,
        "queue_ns": dequeued.wall - queued.wall,
        "launch_ns": begin.wall - dequeued.wall,
        "worker_ns": end.wall - begin.wall,
        "worker_cpu_ns": end.cpu - begin.cpu,
        "worker_preemptions": end.preemptions - begin.preemptions,
        "worker_yields": end.yields - begin.yields,
        "resume_ns": resumed.wall - end.wall,
        "collect_ns": merge.wall - resumed.wall,
        "merge_ns": merged.wall - merge.wall,
        "install_ns": installed.wall - merged.wall,
        "max_queue_ns": max(d.wall - q.wall for q, d, _, _ in workers),
        "finish_spread_ns": end.wall - first_end,
        "submitted_before_first_end": sum(q.wall < first_end for q, *_ in workers),
        "peak_callbacks": peak,
        "worker_threads": len({w[2].thread for w in workers}),
        "reserve_faults": allocated.minor - reserve.minor,
        "touch_faults": dispatch.minor - allocated.minor,
        "worker_faults": sum(e.minor - b.minor for _, _, b, e in workers),
        "merge_faults": merged.minor - merge.minor,
        "major_faults": dispatch.major
        - split.major
        + installed.major
        - resumed.major
        + sum(e.major - b.major for _, _, b, e in workers),
    }


def main() -> None:
    folder = Path(__file__).resolve().parent
    with (folder.parent / "samples.csv").open() as source:
        oracles = {
            (r["case"], r["threads"]): r["digest"] for r in csv.DictReader(source)
        }
    fields = ("case", "threads", "round", "pair", "arm")
    with (folder / "samples.csv").open() as source:
        for i, row in enumerate(csv.DictReader(source)):
            if row["digest"] != oracles[row["case"], row["threads"]] or (
                row["rows"],
                row["batches"],
            ) != ("1000000", "1"):
                raise ValueError("unexpected output")
            result = {name: row[name] for name in fields}
            result.update(breakdown(row["trace"], int(row["threads"])))
            if not i:
                writer = csv.DictWriter(sys.stdout, result, lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)


if __name__ == "__main__":
    main()
