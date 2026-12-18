"""Collect per-sample bridge diagnostics without changing source or sink behavior."""

from __future__ import annotations

import csv
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from implementation.measure import run_case
from measure_all import worker
from summarize_all import summarize

ROOT = Path(os.environ["CS_RESULTS"])
NAMES = ("stream-mean", "stream-demean")


def totals(profile):
    if profile["dropped"]:
        raise ValueError("incomplete callback profile")
    result = {}
    for name, key in (("source.next", "source"), ("_native_write", "sink")):
        records = [
            row
            for row in profile["records"]
            if row["callback"] == name and row["outcome"] == "completed"
        ]
        if name == "source.next":
            # Omit EOF and the initial poll that opened the readiness gate.
            if len(records) not in (20, 21):
                raise ValueError(f"unexpected number of source polls: {len(records)}")
            records = records[-20:-1]
        elif len(records) != 10:
            raise ValueError(f"unexpected number of writes: {len(records)}")
        prev = 0
        for stage in ("attached", "queued", "dispatched", "completed", "elapsed"):
            total = sum(r[stage + "_ns"] for r in records)
            result[key + "_" + stage + "_ns"] = total - prev
            prev = total
    return result


def profile_worker(arm, name, threads, folder):
    import benchmarks.engine_stream as es
    from benchmarks.report_operator_measure import ReportOperatorCase

    original = ReportOperatorCase.sample
    ready = es._measure_ready_clock
    push = es._push_processing_events
    write = es._CollectSink.write
    concat = es.pa.concat_tables
    times = {}
    job = None

    async def traced_push(*args):
        await push(*args)
        times["pushed"] = perf_counter_ns()

    async def traced_write(self, batch):
        start = perf_counter_ns()
        await write(self, batch)
        end = perf_counter_ns()
        times["write_ns"] += end - start
        times["last_write"] = end

    def traced_concat(*args, **kwargs):
        start = perf_counter_ns()
        table = concat(*args, **kwargs)
        times["concat_ns"] = perf_counter_ns() - start
        return table

    async def traced_ready(bindings, **kwargs):
        nonlocal job
        job = bindings.job._inner
        job._enable_callback_profiling()
        times.clear()
        times["write_ns"] = 0
        with patch.object(es.pa, "concat_tables", traced_concat):
            output = await ready(bindings, **kwargs)
        started = output[2]["processing_started_ns"]
        ended = output[2]["processing_ended_ns"]
        times["push_ns"] = times.pop("pushed") - started
        times["after_push_ns"] = ended - started - times["push_ns"]
        times["after_write_ns"] = ended - times.pop("last_write")
        return output

    def traced_sample(self):
        nonlocal job
        sample = original(self)
        profile = json.loads(job._take_callback_profile())
        job = None
        with (ROOT / (name + "-" + arm + ".jsonl")).open("a") as dst:
            print(json.dumps({**times, **totals(profile)}), file=dst)
        return sample

    with ExitStack() as stack:
        for obj, key, hook in (
            (es, "_measure_ready_clock", traced_ready),
            (es, "_push_processing_events", traced_push),
            (es._CollectSink, "write", traced_write),
            (ReportOperatorCase, "sample", traced_sample),
        ):
            stack.enter_context(patch.object(obj, key, hook))
        worker(arm, name, threads, folder)


def run():
    reports = []
    with (ROOT / "samples.csv").open("x", newline="") as dest:
        writer = None
        for name in NAMES:
            traced = os.environ["TRACE"] == "1"
            if traced:
                rows = run_case(name, 4, ROOT, __file__)
                for arm in ("base", "candidate"):
                    lines = (
                        (ROOT / (name + "-" + arm + ".jsonl")).read_text().splitlines()
                    )
                    for row, line in zip(
                        (r for r in rows if r["arm"] == arm), lines, strict=True
                    ):
                        row.update(json.loads(line))
            else:
                rows = run_case(
                    name,
                    4,
                    ROOT,
                    str(
                        Path(__file__).resolve().parents[1]
                        / "operators"
                        / "measure_all.py"
                    ),
                )
            if writer is None:
                writer = csv.DictWriter(dest, list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            dest.flush()
            with (ROOT / "samples.csv").open() as src:
                report = summarize(name, list(csv.DictReader(src)))
                reports.append(report)
                print(json.dumps(report), flush=True)
    with (ROOT / "summary.csv").open("x", newline="") as dst:
        writer = csv.DictWriter(dst, list(reports[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(reports)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        with TemporaryDirectory(dir=ROOT) as folder:
            profile_worker(sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(folder))
    else:
        run()
