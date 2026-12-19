"""Replay only the fixed stream filter comparison in plan.md."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil
import pyarrow as pa

from benchmarks import engine_comparison as suite
from benchmarks import engine_stream as stream
from benchmarks.warm_stream import _QueueSink
from calc_flow import Runtime, _native
from calc_flow.symbolic import Program, table_input
from scripts.benchmark_suite.process import child_environment
from scripts.benchmark_suite.report import ROUNDS, SAMPLES, comparison

ROOT = Path.cwd()
OUT = ROOT / "target/filter-impl/pr-comparison"
CASES = ("stream", "sql", "mixed", "price", "polars", "datafusion")
EXTERNAL = ("polars", "datafusion")
REPEATED = ("sql", "mixed", "price")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def emit(**item):
    print(json.dumps(item), flush=True)


def verify(table, expected):
    if table.column_names != expected.column_names or any(
        not table[name].equals(expected[name]) for name in table.column_names
    ):
        raise ValueError("ordered filter result mismatch")
    return dict(
        rows=table.num_rows, size=table.nbytes, chunks=table["sequence"].num_chunks
    )


def snapshot() -> dict:
    available = psutil.virtual_memory().available
    if available < 4 << 30 or os.getloadavg()[1] >= os.cpu_count():
        raise RuntimeError("insufficient resources")
    result = {"arrow_bytes": pa.total_allocated_bytes(), "available": available}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"VmRSS", "RssAnon", "RssFile", "VmHWM"}:
            count, unit = value.split()
            if unit != "kB":
                raise ValueError(unit)
            result[key] = int(count)
    if result["VmHWM"] > 24 << 20:
        raise RuntimeError("process exceeded 24 GiB")
    return result


def price_program() -> Program:
    quotes = table_input(
        "quotes",
        schema=stream.QUOTE_FIELDS,
        entity_by=("symbol",),
        event_time="event_time",
        sequence_by=("sequence",),
    )
    rows = quotes.filter(quotes["price"] < 112.0)
    output = rows.select("sequence", value=rows["price"])
    return Program(
        "suite-stream", mode="stream", inputs=(quotes,), outputs=(("result", output),)
    )


def repeated_input(label):
    rows = 1_000_000
    data = suite.workload(rows, scenario="filter", table_batch_rows=rows)
    table = data.table
    if label == "mixed":
        sequence = np.random.default_rng(20261219).permutation(
            table["sequence"].to_numpy()
        )
        field = table.schema.field("sequence")
        table = table.set_column(
            table.column_names.index("sequence"),
            field,
            pa.array(sequence, type=field.type),
        )
    if label == "price":
        prices = table["price"].to_numpy()
        keep = prices < 112.0
        reference = pa.table(
            {"sequence": table["sequence"].to_numpy()[keep], "value": prices[keep]}
        )
        return table, reference, price_program()
    reference = suite.expected_output(replace(data, table=table), "filter")
    return table, reference, stream.stream_program("filter")


async def repeated(label, root, info):
    table, reference, program = repeated_input(label)
    source = stream._ReadySource()
    sink = _QueueSink()
    runtime = Runtime()
    if runtime.worker_threads != 4 or len(table.to_batches()) != 1:
        raise ValueError("unexpected worker count or input layout")
    plan = program.compile_stream(runtime)
    batch = stream.Batch.from_pyarrow(table)
    job = await stream.StreamingRunner(
        plan,
        {
            "input": stream.SourceBinding(
                source, watermark_policy=stream.SourceProvidedWatermarks()
            )
        },
        {"output": [stream.SinkBinding.ordinary("steady", sink)]},
        stream.ManagedCheckpointRuntime(root),
        config=stream.StreamRuntimeConfig(
            checkpointing=True,
            checkpoint_interval=timedelta(hours=24),
            edge_budget=stream.EdgeBudget(max_rows=1_000_000, max_bytes=64 << 20),
        ),
    ).start_async()
    try:
        await asyncio.wait_for(source.ready.wait(), timeout=20)
        emit(**info, input_bytes=table.nbytes, ready=snapshot())
        while line := await asyncio.to_thread(sys.stdin.readline):
            index = int(line)
            cursor = stream.Cursor((index + 1).to_bytes(8, "big"), {"index": index})
            event = stream.Data(batch, cursor)
            before = snapshot()
            Path("/proc/self/clear_refs").write_text("5")
            start = time.perf_counter_ns()
            await source.push(event)
            result = await sink.receive(timeout=20)
            end = time.perf_counter_ns()
            output = snapshot()
            checked = verify(result, reference)
            del result
            await asyncio.sleep(0)
            emit(
                index=index,
                seconds=(end - start) / 1e9,
                entered_ms=(sink.entered_at - start) / 1e6,
                arrow_us=sink.convert_ns / 1e3,
                before=before,
                output=output,
                released=snapshot(),
                **checked,
            )
        await source.push(None)
        outcome = await asyncio.wait_for(job.wait_async(), timeout=20)
        if outcome.state != "completed" or not sink._tables.empty():
            raise RuntimeError(outcome)
    finally:
        await job.cancel_async()


def check_messages(case, side):
    source = case.data.table
    buffers = [
        b
        for col in source.columns
        for chunk in col.chunks
        for b in chunk.buffers()
        if b is not None
    ]
    parts = [
        event.batch.to_pyarrow()
        for event in case.events
        if isinstance(event, stream.Data)
    ]
    if [t.num_rows for t in parts] != [1_000_000] * 10 or not pa.concat_tables(
        parts
    ).equals(source, check_metadata=True):
        raise ValueError("filter messages changed")
    counts = [
        sum(
            any(
                0 <= b.address - origin.address <= origin.size - b.size
                for origin in buffers
            )
            for col in part.columns
            for chunk in col.chunks
            for b in chunk.buffers()
            if b is not None
        )
        for part in parts
    ]
    if counts != [0 if side == "base" else 5] * 10 or any(
        len(t.to_batches()) != 1 for t in parts
    ):
        raise ValueError(counts)
    return counts


def lifecycle(label, side, root, info):
    backend = "calc-flow-stream" if label == "stream" else label
    config = dict(backend=backend, scenario="filter", rows=10_000_000)
    clock = {}
    original_push = stream._push_processing_events
    original_write = stream._CollectSink.write

    def historical(config):
        data = suite.workload(config["rows"], scenario="filter")
        return data, data

    async def push(*args, **kwargs):
        clock["ready"] = time.perf_counter_ns()
        await original_push(*args, **kwargs)

    async def write(sink, batch):
        await original_write(sink, batch)
        clock.setdefault("first", time.perf_counter_ns())
        clock["writes"] += 1

    with ExitStack() as stack:
        if label == "stream":
            if side == "base":
                stack.enter_context(
                    patch.object(suite, "_workloads_for_case", historical)
                )
            stack.enter_context(patch.object(stream, "_push_processing_events", push))
            stack.enter_context(patch.object(stream._CollectSink, "write", write))
        case = suite.EngineCase(config, root)
        stack.callback(case.close)
        if label == "stream":
            info["shared"] = check_messages(case, side)
        elif label == "polars":
            import polars as pl

            if pl.thread_pool_size() != 4:
                raise ValueError("unexpected Polars pool")
            info["polars"] = pl.__version__
        else:
            import datafusion

            info["datafusion"] = datafusion.__version__
        emit(**info, input_bytes=case.data.table.nbytes, ready=snapshot())
        for line in sys.stdin:
            clock.clear()
            clock["writes"] = 0
            before = snapshot()
            Path("/proc/self/clear_refs").write_text("5")
            start = time.perf_counter_ns()
            if label == "stream":
                result, seconds = case._stream()
            else:
                result = case.calculate()
            end = time.perf_counter_ns()
            output = snapshot()
            if label == "datafusion" and not result["sequence"].equals(
                case.expected["sequence"]
            ):
                # SQL without ORDER BY may return the partitions in any order.
                checked = verify(result.sort_by("sequence"), case.expected)
                checked.update(chunks=result["sequence"].num_chunks, reordered=True)
            else:
                checked = verify(result, case.expected)
            if not case.validate(result)["passed"]:
                raise ValueError("suite oracle failed")
            del result
            if label == "stream":
                if (
                    clock["writes"] != 10
                    or not start < clock["ready"] < clock["first"] < end
                ):
                    raise ValueError(clock)
                checked.update(
                    start_ms=(clock["ready"] - start) / 1e6,
                    first_ms=(clock["first"] - start) / 1e6,
                    ready_first_ms=(clock["first"] - clock["ready"]) / 1e6,
                    call_ms=(end - start) / 1e6,
                )
            else:
                seconds = (end - start) / 1e9
            emit(
                index=int(line),
                seconds=seconds,
                before=before,
                output=output,
                released=snapshot(),
                **checked,
            )


def worker(label, side, expected):
    native = digest(Path(_native.__file__))
    if native != expected or os.sched_getaffinity(0) != {20, 22, 24, 26}:
        raise RuntimeError("unexpected extension or affinity")
    info = dict(
        native=native, numpy=np.__version__, arrow=pa.__version__, before=snapshot()
    )
    with tempfile.TemporaryDirectory(dir=OUT) as root:
        if label in REPEATED:
            asyncio.run(repeated(label, Path(root), info))
        else:
            lifecycle(label, side, Path(root), info)


def pair(label, number, hashes):
    sides = ("candidate",) if label in EXTERNAL else ("base", "candidate")
    if number % 2:
        sides = sides[::-1]
    workers = {}
    report = {}
    with ExitStack() as stack:
        for side in sides:
            env = child_environment(
                OUT / side, source=ROOT, tokio_threads=4, polars_threads=4
            )
            if os.environ.get("FILTER_REFERENCE_SITE"):
                env["PYTHONPATH"] += os.pathsep + os.environ["FILTER_REFERENCE_SITE"]
            proc = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, __file__, label, side, hashes[side]],
                    env=env,
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            )
            stack.callback(proc.stdin.close)
            workers[side] = proc
            report[side] = dict(fixture=json.loads(proc.stdout.readline()), samples=[])
        count = 50 if label in REPEATED else SAMPLES
        for index in range(count + 1):
            for side in sides if index == 0 or index % 2 else sides[::-1]:
                proc = workers[side]
                print(index, file=proc.stdin, flush=True)
                item = json.loads(proc.stdout.readline())
                if item["index"] != index:
                    raise ValueError("unexpected sample")
                report[side]["samples"].append(item)
        for proc in workers.values():
            proc.stdin.close()
            if proc.wait(timeout=20):
                raise RuntimeError("worker failed")
    return report


def summarize(label, rounds, metric):
    def series(side):
        return [[metric(s) for s in r[side]["samples"][1:]] for r in rounds]

    external = label in EXTERNAL
    return comparison(
        dict(
            id=label,
            correctness=True,
            comparison="external" if external else "interleaved",
            baseline=[] if external else series("base"),
            candidate=series("candidate"),
        )
    )


def main():
    start = time.monotonic()
    hashes = {
        k: digest(OUT / k / "calc_flow/_native.so") for k in ("base", "candidate")
    }
    if hashes["base"] == hashes["candidate"]:
        raise RuntimeError("identical builds")
    runs = {label: [] for label in CASES}
    meta = dict(
        python=platform.python_version(),
        host=platform.platform(),
        hashes=hashes,
        load=os.getloadavg(),
        start=time.time(),
        affinity=sorted(os.sched_getaffinity(0)),
    )
    with gzip.open(OUT / "samples.jsonl.gz", "xt") as log:
        print(json.dumps(meta), file=log, flush=True)
        for i in range(ROUNDS):
            for label in CASES if not i else CASES[::-1]:
                measured = pair(label, i, hashes)
                runs[label].append(measured)
                print(
                    json.dumps(dict(label=label, round=i, **measured)),
                    file=log,
                    flush=True,
                )
                print(label, i, "validated", flush=True)
    metrics = dict(
        ms=lambda s: s["seconds"] * 1000, MiB=lambda s: s["output"]["VmHWM"] / 1024
    )
    stats = {
        label: {
            name: summarize(label, rounds, metric) for name, metric in metrics.items()
        }
        for label, rounds in runs.items()
    }
    stats["elapsed_seconds"] = time.monotonic() - start
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
