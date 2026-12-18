"""Measure three deployment choices on the same streaming mean implementation."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import os
import resource
import statistics
import sys
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from implementation.measure import ARMS, fingerprint, observe, run_case

from scripts.benchmark_suite.issue406_measurement import (
    PhaseClock,
    validate_cpu_evidence,
)
from scripts.benchmark_suite.report import ROUNDS, SAMPLES, comparison
from scripts.toolkit import linear_percentile

ROWS = 64_000
NAMES = ("mean", "demean")
CASES = ("shared", "serial-mean", "serial-demean", "batch-mean", "batch-demean")


def settings(case, arm):
    candidate = arm == "candidate"
    threads = 1 if candidate and case.startswith("serial-") else 4
    size = 32_000 if candidate and case.startswith("batch-") else 6400
    jobs = 2 if case == "shared" and not candidate else 1
    return threads, size, jobs


async def process(programs, events, root, threads, size):
    import benchmarks.engine_stream as es
    from calc_flow import Runtime

    class Sink(es._CollectSink):
        async def write(self, batch):
            await super().write(batch)
            if len(self.tables) == 1:
                self.first_ns = time.perf_counter_ns()

    # A common start and stop gate keeps setup and EOF out of both job clocks.
    ready = asyncio.Event()
    done = asyncio.Event()
    sinks = []
    clocks = []
    metrics = []
    clock = None
    cpu = None
    measure = es._measure_ready_clock

    async def synchronized(bindings, **kwargs):
        nonlocal clock, cpu
        await bindings.sources["input"].ready.wait()
        sinks.append(bindings.sink)
        if len(sinks) == len(programs):
            clock = PhaseClock("processing")
            ready.set()
        await ready.wait()
        result = await measure(bindings, **kwargs)
        clocks.append(result[2])
        if len(clocks) == len(programs):
            cpu = clock.finish()
            done.set()
        await done.wait()
        metrics.append(observe(bindings.job.status()))
        return result

    runtime = Runtime()
    with (
        patch.object(es, "_CollectSink", Sink),
        patch.object(es, "_measure_ready_clock", synchronized),
    ):
        results = await asyncio.gather(
            *(
                es.run_stream(
                    p.compile_stream(runtime), {"input": events}, root / str(i), ROWS
                )
                for i, p in enumerate(programs)
            )
        )
    validate_cpu_evidence(cpu, threads=threads, budget=float(max(2, threads)))
    start = min(c["processing_started_ns"] for c in clocks)
    end = max(c["processing_ended_ns"] for c in clocks)
    first = max(s.first_ns for s in sinks)
    boundaries = [[t.num_rows for t in sink.tables] for sink in sinks]
    if (
        boundaries != [[size] * (ROWS // size)] * len(programs)
        or not start < first <= end
    ):
        raise ValueError("unexpected delivery cadence")
    return [table for table, _ in results], dict(
        seconds=(end - start) / 1e9,
        first_seconds=(first - start) / 1e9,
        cpu_seconds=cpu["process_cpu_seconds"],
        clock_wall=cpu["wall_seconds"],
        output_rows="/".join("|".join(map(str, batch)) for batch in boundaries),
        writes=sum(map(len, boundaries)),
        **{key: sum(m[key] for m in metrics) for key in metrics[0]},
    )


def check(tables, expected, hashes):
    import numpy as np
    import pyarrow as pa

    names = list(expected)
    shared = len(tables) == 1 and len(names) == 2
    columns = {"sequence": tables[0]["sequence"]}
    for i, name in enumerate(names):
        table = tables[0] if shared else tables[i]
        if table.column_names != ["sequence", *(names if shared else ["value"])]:
            raise ValueError("unexpected projection")
        sequence = table["sequence"]
        col = table[name if shared else "value"]
        if (
            sequence.type != pa.uint64()
            or sequence.null_count
            or col.type != pa.float64()
            or col.null_count
        ):
            raise ValueError("unexpected type or validity")
        np.testing.assert_array_equal(
            sequence.to_numpy(), np.arange(ROWS, dtype=np.uint64)
        )
        np.testing.assert_allclose(col.to_numpy(), expected[name], rtol=1e-7, atol=1e-8)
        digest = hashlib.sha256(str(col.type).encode())
        digest.update(sequence.to_numpy().tobytes())
        digest.update(col.to_numpy().tobytes())
        if digest.hexdigest() != hashes[name]:
            raise ValueError(f"output differs from earlier single operator {name}")
        columns[name] = col
    # Compare a single logical table across job counts and chunk sizes. The
    # delivered batch lengths were checked separately and retained in output_rows.
    logical = pa.table(columns).combine_chunks()
    return dict(
        rows=logical.num_rows,
        digest=fingerprint(logical),
        batch_rows="|".join(str(b.num_rows) for b in logical.to_batches()),
    )


def worker(root, arm, case, assigned):
    threads, size, jobs = settings(case, arm)
    if threads != assigned:
        os.sched_setaffinity(0, {20})
        os.execve(
            sys.executable,
            [sys.executable, "-P", __file__, arm, case, str(threads)],
            dict(os.environ, TOKIO_WORKER_THREADS=str(threads)),
        )
    from check_shared import shared_program

    from benchmarks.engine_stream import stream_events
    from benchmarks.report_operator_comparison import _program, _table
    from benchmarks.report_operator_inputs import columns
    from benchmarks.report_operator_oracles import oracle
    from calc_flow import Data, Watermark, _native

    site = Path(os.environ[arm.upper() + "_SITE"])
    if (
        Path(_native.__file__).resolve() != (site / "calc_flow/_native.so").resolve()
        or sorted(os.sched_getaffinity(0)) != [20, 22, 24, 26][:threads]
        or int(os.environ["TOKIO_WORKER_THREADS"]) != threads
    ):
        raise ValueError("unexpected CPU settings or native build")
    names = NAMES if case == "shared" else (case.split("-")[1],)
    data = columns(ROWS, 64)
    table = _table(data)
    events = stream_events(table, 64, batch_rows=size)
    if [type(e) for e in events[:-1]] != [Data, Watermark] * (ROWS // size) or any(
        e.batch.num_rows != size for e in events[:-1:2]
    ):
        raise ValueError("unexpected source events")
    if case == "shared" and jobs == 1:
        programs = [shared_program(table.schema)]
    else:
        programs = [_program(table, "cs_" + n).for_mode("stream") for n in names]
    expected = {n: oracle("cs_" + n, data, 64) for n in names}
    reference = Path(__file__).resolve().parent.parent / "mean-stream/shared.txt"
    hashes = dict(line.split() for line in reference.read_text().splitlines()[:2])
    with closing(asyncio.new_event_loop()) as loop:
        print("ready", flush=True)
        for line in sys.stdin:
            if line.strip() == "stop":
                loop.run_until_complete(loop.shutdown_asyncgens())
                return
            with TemporaryDirectory(dir=root) as folder:
                sample = process(programs, events, Path(folder), threads, size)
                tables, metrics = loop.run_until_complete(asyncio.wait_for(sample, 30))
            row = dict(
                **metrics,
                **check(tables, expected, hashes),
                passed=True,
                workers=threads,
                jobs=jobs,
                source_events=(len(events) - 1) * jobs,
                peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            print(json.dumps(row, allow_nan=False), flush=True)


def summarize(case, rows):
    paired = dict(id=case, comparison="interleaved", rows=ROWS, correctness=True)
    summary = dict(case=case)
    for arm, side in zip(ARMS, ("baseline", "candidate"), strict=True):
        subset = [r for r in rows if r["arm"] == arm and int(r["pair"]) > 0]
        paired[side] = [
            [float(r["seconds"]) for r in subset if int(r["round"]) == rnd]
            for rnd in (1, 2)
        ]
        for field, label in (
            ("seconds", "p50"),
            ("first_seconds", "first"),
            ("cpu_seconds", "cpu"),
        ):
            summary[f"{arm}_{label}_ms"] = (
                statistics.median(float(r[field]) for r in subset) * 1000
            )
        summary[f"{arm}_p95_ms"] = (
            linear_percentile([float(r["seconds"]) for r in subset], 0.95) * 1000
        )
        summary[f"{arm}_peak_mib"] = (
            max(int(r["peak_process_kib"]) for r in subset) / 1024
        )
    result = comparison(paired)
    summary.update(change_percent=result["change_percent"], verdict=result["verdict"])
    for i, interval in enumerate(result["round_intervals"], 1):
        for k in ("median", "low", "high", "coverage"):
            summary[f"r{i}_{k}"] = interval[k]
    return summary


def run(root):
    if (ROUNDS, SAMPLES) != (2, 10):
        raise ValueError("sample count differs from plan")
    with (
        (root / "samples.csv").open("x", newline="") as raw,
        (root / "summary.csv").open("x", newline="") as output,
    ):
        for case in CASES:
            rows = run_case(case, 4, root, __file__)
            for row in rows:
                row["threads"] = row.pop("workers")
                row["logical_batch_rows"] = row.pop("batch_rows")
            result = summarize(case, rows)
            if case == CASES[0]:
                samples = csv.DictWriter(raw, rows[0], lineterminator="\n")
                samples.writeheader()
                summary = csv.DictWriter(output, result, lineterminator="\n")
                summary.writeheader()
            samples.writerows(rows)
            summary.writerow(result)
            raw.flush()
            output.flush()
            print(case, len(rows), "samples checked", flush=True)


if __name__ == "__main__":
    folder = Path(os.environ["CS_RESULTS"])
    if len(sys.argv) == 4:
        worker(folder, sys.argv[1], sys.argv[2], int(sys.argv[3]))
    else:
        run(folder)
