"""Check both rolling callbacks and export timings for one two-batch job per row."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import NamedTuple


class Event(NamedTuple):
    tag: str
    key: int
    ns: int
    thread: str
    cpu: int


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def callback(
    events: list[Event],
    tasks: list[tuple[Event, Event, Event]],
    bounds: tuple[int, int],
    lanes: int,
) -> dict[str, int]:
    left, right = bounds
    dispatch, resumed, installed = [
        e.ns
        for e in events
        if e.tag in ("dispatch", "resumed", "installed") and left <= e.ns <= right
    ]
    work = [(q, b, e) for q, b, e in tasks if dispatch <= q.ns <= resumed]
    require(len(work) == lanes, "wrong task count")
    require(all(e.ns <= resumed for _, _, e in work), "task crossed join")
    peak = max(sum(b.ns <= at.ns < e.ns for _, b, e in work) for _, at, _ in work)
    first_end = min(e.ns for _, _, e in work)
    last = max((b for _, b, _ in work), key=lambda b: b.ns)
    submitted = {q.cpu for q, _, _ in work}
    started = {b.cpu for _, b, _ in work}
    return {
        "first_submit_ns": min(q.ns for q, _, _ in work) - dispatch,
        "max_wait_ns": max(b.ns - q.ns for q, b, _ in work),
        "dispatch_ns": resumed - dispatch,
        "install_ns": installed - resumed,
        "overlap": peak,
        "threads": len({b.thread for _, b, _ in work}),
        "start_cpus": len(started),
        "submit_cpus": len(submitted),
        "shared_cpus": len(submitted & started),
        "last_reused": int(
            any(e.thread == last.thread and e.ns < last.ns for _, _, e in work)
        ),
        "queued_before_end": sum(q.ns < first_end for q, _, _ in work),
    }


def phases(row: dict[str, str]) -> dict[str, int]:
    start, mid, end = (int(row[k]) for k in ("started_ns", "first_done_ns", "ended_ns"))
    require(start < mid < end, "unexpected delivery times")
    require(round(float(row["seconds"]) * 1e9) == end - start, "clock mismatch")
    events = sorted((Event(*e) for e in json.loads(row["trace"])), key=lambda e: e.ns)
    cpus = [20, 22] if row["case"].endswith("/cpu-2") else [20, 22, 24, 26]
    require(all(e.cpu in cpus for e in events), "CPU outside the worker mask")
    lanes = int(row["threads"])
    active = lanes > 1 and not row["case"].endswith("/small")
    result = {"first_ns": mid - start, "next_ns": end - mid}
    groups = [e for e in events if e.tag in ("dispatch", "resumed", "installed")]
    require(
        [e.tag for e in groups]
        == ["dispatch", "resumed", "installed"] * (2 if active else 0),
        "wrong callback order",
    )
    remaining = [e for e in events if e not in groups]
    index = {(e.tag, e.key): e for e in remaining}
    require(len(index) == len(remaining), "duplicate event")
    queues = [e for e in events if e.tag == "queued"]
    n = len(cpus)
    if not events:
        require(not active, "missing pool for parallel work")
        return result
    require(len(index) == 2 + 2 * n + 3 * len(queues), "missing events")
    pool, spawned = index["pool", n], index["spawned", 0]
    require(pool.ns <= spawned.ns, "bad spawn clock")
    threads = {}
    for i, cpu in enumerate(cpus):
        entry, ready = index["entry", i], index["ready", i]
        require(pool.ns <= entry.ns <= ready.ns, "bad worker clock")
        require(entry.thread == ready.thread, "worker identity changed")
        threads[ready.thread] = ready
        if row["arm"] == "candidate":
            require(ready.cpu == cpu, "wrong worker placement")
    require(len(threads) == n, "worker count mismatch")
    tasks = []
    for q in queues:
        begin, finish = index["start", q.key], index["end", q.key]
        ready = threads[begin.thread]
        require(spawned.ns <= q.ns <= begin.ns <= finish.ns, "bad task clock")
        require(ready.ns <= begin.ns and finish.thread == begin.thread, "wrong worker")
        if row["arm"] == "candidate":
            require(
                begin.cpu == finish.cpu == ready.cpu,
                "CPU changed on a pinned worker",
            )
        tasks.append((q, begin, finish))
    if active:
        require(
            groups[0].ns <= pool.ns <= spawned.ns <= groups[1].ns,
            "wrong pool lifetime",
        )
        require(
            sum(q.ns <= groups[-1].ns for q in queues) == 2 * lanes,
            "unexpected work",
        )
        result["spawn_ns"] = spawned.ns - pool.ns
        result["last_ready_ns"] = max(e.ns for e in threads.values()) - pool.ns
        result["ready_before_submit"] = sum(
            e.ns <= queues[0].ns for e in threads.values()
        )
        result["ready_before_next"] = sum(
            e.ns <= groups[3].ns for e in threads.values()
        )
        for label, bounds in [("first", (start, mid)), ("next", (mid, end))]:
            data = callback(events, tasks, bounds, lanes)
            result.update({f"{label}_{k}": v for k, v in data.items()})
    else:
        require(pool.ns > end, "control pool active during measurement")
    return result


def main() -> None:
    folder = Path(__file__).resolve().parent
    with (folder / "samples.csv").open() as source:
        keys = ("case", "threads", "round", "pair", "arm")
        rows = []
        for row in csv.DictReader(source):
            result = {k: row[k] for k in keys}
            rows.append(dict(result, **phases(row)))
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
