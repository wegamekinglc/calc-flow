"""Paired rollout checks for the Arrow kernels and the shared 12-output graph."""

from __future__ import annotations

import asyncio
import csv
import json
import os
import resource
import statistics
import sys
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from implementation.measure import ARMS, fingerprint, observe, run_case
from measure_all import CPUS
from measure_all import worker as operator_worker

from scripts.benchmark_suite.issue406_measurement import (
    PhaseClock,
    validate_cpu_evidence,
)
from scripts.benchmark_suite.report import ROUNDS, SAMPLES, comparison
from scripts.toolkit import linear_percentile

CASES = (
    "batch-demean",
    "batch-zscore",
    "batch-rank",
    "shared-worker",
    "shared-session",
)
CHUNK = 384


async def ready_stream(program, events, runtime, root):
    from benchmarks import engine_stream as es
    from benchmarks.engine_lifecycle import AcceptanceBindings, run_with_completion
    from calc_flow import (
        SinkBinding,
        SourceBinding,
        SourceProvidedWatermarks,
        StreamingRunner,
        StreamRuntimeConfig,
    )

    plan = program.compile_stream(runtime)
    (name,) = plan.source_binding_ids
    (output,) = plan.sink_binding_ids
    source, sink = es._ReadySource(), es._CollectSink(3072)
    job = await StreamingRunner(
        plan,
        {name: SourceBinding(source, watermark_policy=SourceProvidedWatermarks())},
        {output: [SinkBinding.ordinary("suite", sink)]},
        config=StreamRuntimeConfig(checkpointing=False),
    ).start_async()
    bindings = AcceptanceBindings(
        job=job, sources={name: source}, sink=sink, streams={name: events[:-1]}
    )

    async def timed():
        table, seconds, clocks = await es._measure_ready_clock(
            bindings, phase_clock=PhaseClock
        )
        observe(job.status())
        await source.push(None)
        return table, seconds, clocks["cpu_evidence"]

    try:
        result = await run_with_completion(
            timed(),
            job.wait_async(),
            on_failure=lambda error: es.stream_failure(
                root, job, bindings.sources, sink, error
            ),
        )
        return *result, [x.num_rows for x in sink.tables]
    finally:
        await job.cancel_async()


def ready_session(program, events, runtime):
    import pyarrow as pa

    from calc_flow import SourceProvidedWatermarks

    with program.session(
        runtime=runtime, watermarks=SourceProvidedWatermarks()
    ) as session:
        clock = PhaseClock("processing")
        start = time.perf_counter_ns()
        tables = [
            session.push({"quotes": data.batch}, watermark=mark)["out"]
            for data, mark in zip(events[:-1:2], events[1:-1:2], strict=True)
        ]
        table = pa.concat_tables(tables)
        seconds = (time.perf_counter_ns() - start) / 1e9
        cpu = clock.finish()
        if session.finish()["out"].num_rows:
            raise ValueError("unclosed group")
    return table, seconds, cpu, [x.num_rows for x in tables]


def worker(arm, case, threads, root):
    if case.startswith("batch-"):
        operator_worker(arm, case, threads, root)
        return
    single = case == "shared-worker" and arm == "candidate"
    from verify import ROWS, check_plan, declaration, fixture, validate

    from calc_flow import Batch, Cursor, Data, Runtime, Watermark, _native

    site = Path(os.environ["CANDIDATE_SITE"])
    runtime = Runtime.single_worker() if single else Runtime()
    if (
        sorted(os.sched_getaffinity(0)) != CPUS[:threads]
        or runtime.worker_threads != threads
        or int(os.environ["TOKIO_WORKER_THREADS"]) != 4
        or Path(_native.__file__).resolve() != (site / "calc_flow/_native.so").resolve()
    ):
        raise ValueError("wrong build or CPU settings")
    table, order = fixture("canonical")
    program = declaration(table, "canonical").for_mode("stream")
    check_plan(program)
    events = []
    for start in range(0, ROWS, CHUNK):
        part = table.slice(start, CHUNK)
        events.extend(
            [
                Data(
                    Batch.from_pyarrow(part),
                    Cursor((start + CHUNK).to_bytes(8, "big"), {}),
                ),
                Watermark(part["stamp"][-1].as_py()),
            ]
        )
    events.append(None)
    with closing(asyncio.new_event_loop()) as loop:
        print("ready", flush=True)
        for line in sys.stdin:
            if line.strip() == "stop":
                loop.run_until_complete(loop.shutdown_asyncgens())
                return
            if case == "shared-session" and arm == "candidate":
                result = ready_session(program, events, runtime)
            else:
                result = loop.run_until_complete(
                    asyncio.wait_for(ready_stream(program, events, runtime, root), 30)
                )
            output, seconds, cpu, batches = result
            validate_cpu_evidence(cpu, threads=threads, budget=float(max(2, threads)))
            validate(output, order)
            if batches != [CHUNK] * 8:
                raise ValueError("unexpected boundaries")
            row = dict(
                rows=ROWS,
                seconds=seconds,
                passed=True,
                digest=fingerprint(output),
                batch_rows="|".join(map(str, batches)),
                cpu_seconds=cpu["process_cpu_seconds"],
                clock_wall=cpu["wall_seconds"],
                peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            print(json.dumps(row, allow_nan=False), flush=True)


def summarize(case, rows):
    spec = dict(
        id=case, comparison="interleaved", correctness=True, rows=rows[0]["rows"]
    )
    summary = dict(case=case)
    for arm, label in zip(ARMS, ("baseline", "candidate"), strict=True):
        subset = [r for r in rows if r["arm"] == arm and int(r["pair"]) > 0]
        spec[label] = [
            [float(r["seconds"]) for r in subset if int(r["round"]) == rnd]
            for rnd in (1, 2)
        ]
        seconds = [float(r["seconds"]) for r in subset]
        summary[arm + "_p50_ms"] = statistics.median(seconds) * 1000
        summary[arm + "_p95_ms"] = linear_percentile(seconds, 0.95) * 1000
        summary[arm + "_cpu_ms"] = (
            statistics.median(float(r["cpu_seconds"]) for r in subset) * 1000
        )
        summary[arm + "_peak_mib"] = (
            max(int(r["peak_process_kib"]) for r in subset) / 1024
        )
    result = comparison(spec)
    summary.update(change_percent=result["change_percent"], verdict=result["verdict"])
    for i, interval in enumerate(result["round_intervals"], 1):
        for key in ("low", "high", "median", "coverage"):
            summary[f"r{i}_{key}"] = interval[key]
    return summary


def run(root):
    if (ROUNDS, SAMPLES) != (2, 10):
        raise ValueError("paired sample counts changed")
    with (
        (root / "samples.csv").open("x") as raw,
        (root / "summary.csv").open("x") as out,
    ):
        for case in CASES:
            if case.startswith("shared"):
                os.environ["BASE_SITE"] = os.environ["CANDIDATE_SITE"]
            rows = run_case(case, 4, root, __file__)
            for row in rows:
                if case == "shared-worker" and row["arm"] == "candidate":
                    row["threads"] = 1
            report = summarize(case, rows)
            if case == CASES[0]:
                writer = csv.DictWriter(raw, rows[0], lineterminator="\n")
                writer.writeheader()
                summary = csv.DictWriter(out, report, lineterminator="\n")
                summary.writeheader()
            writer.writerows(rows)
            summary.writerow(report)
            raw.flush()
            out.flush()
            print(case, len(rows), "checked", flush=True)


if __name__ == "__main__":
    path = Path(os.environ["CS_RESULTS"])
    if len(sys.argv) == 4:
        arm, case, threads = sys.argv[1:]
        if (arm, case, threads) == ("candidate", "shared-worker", "4"):
            os.sched_setaffinity(0, {20})
            os.execv(sys.executable, [sys.executable, "-P", __file__, arm, case, "1"])
        with TemporaryDirectory(dir=path) as tmp:
            worker(arm, case, int(threads), Path(tmp))
    else:
        run(path)
