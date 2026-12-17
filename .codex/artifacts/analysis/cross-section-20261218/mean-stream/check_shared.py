"""Check the shared declaration and callbacks without timing it."""

from __future__ import annotations

import asyncio
import csv
import hashlib
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa

from benchmarks.engine_stream import _CollectSink, _ReadySource, stream_events
from benchmarks.report_operator_comparison import _table
from benchmarks.report_operator_inputs import columns
from benchmarks.report_operator_oracles import oracle
from calc_flow import (
    Data,
    EdgeBudget,
    ManagedCheckpointRuntime,
    Program,
    Runtime,
    SinkBinding,
    SourceBinding,
    SourceProvidedWatermarks,
    StreamingRunner,
    StreamRuntimeConfig,
    Watermark,
    cs,
    exact_time,
    table_input,
)


def shared_program(schema):
    quotes = table_input(
        "input",
        schema=schema,
        entity_by=("symbol",),
        sequence_by=("sequence",),
        event_time="event_time",
    )
    group = exact_time(quotes["event_time"])
    result = quotes.select(
        "sequence",
        mean=cs.mean(quotes["x"], group=group),
        demean=cs.demean(quotes["x"], group=group),
    )
    return Program(
        "shared", mode="stream", inputs=(quotes,), outputs=(("result", result),)
    )


async def check(root):
    data = columns(64_000, 64)
    table = _table(data)
    program = shared_program(table.schema)
    nodes = program.to_project().model_dump()["graph"]["nodes"]
    specs = [
        n["operator"]["spec"] for n in nodes if n["operator"]["kind"] == "cross_section"
    ]
    if len(specs) != 1 or sorted(o["kind"] for o in specs[0]["outputs"]) != [
        "demean",
        "mean",
    ]:
        raise AssertionError("expected one cross-section node with mean and demean")
    events = stream_events(table, 64, batch_rows=6400)
    source = _ReadySource()
    sink = _CollectSink(64_000)
    job = await StreamingRunner(
        program.compile_stream(Runtime()),
        {"input": SourceBinding(source, watermark_policy=SourceProvidedWatermarks())},
        {"output": [SinkBinding.ordinary("suite", sink)]},
        ManagedCheckpointRuntime(root),
        config=StreamRuntimeConfig(
            checkpointing=True,
            checkpoint_interval=timedelta(hours=24),
            edge_budget=EdgeBudget(max_rows=1_000_000, max_bytes=64 << 20),
        ),
    ).start_async()
    try:
        await source.ready.wait()
        for event in events:
            await source.push(event)
        await job.wait_async()
    finally:
        await job.cancel_async()
    if [t.num_rows for t in sink.tables] != [6400] * 10:
        raise AssertionError("output batch boundaries changed")
    output = pa.concat_tables(sink.tables)
    np.testing.assert_array_equal(output["sequence"].to_numpy(), data["sequence"])
    with (Path(__file__).parent / "profile" / "samples.csv").open() as src:
        rows = list(csv.DictReader(src))
    for name in ("mean", "demean"):
        col = output[name]
        if col.type != pa.float64() or col.null_count:
            raise AssertionError(f"incorrect {name} type or validity")
        np.testing.assert_allclose(
            col.to_numpy(), oracle("cs_" + name, data, 64), rtol=1e-7, atol=1e-8
        )
        digest = hashlib.sha256(str(col.type).encode())
        digest.update(output["sequence"].to_numpy().tobytes())
        digest.update(col.to_numpy().tobytes())
        expected = {r["values"] for r in rows if r["case"] == "stream-" + name}
        if expected != {digest.hexdigest()}:
            raise AssertionError(f"{name} differs from separate execution")
        print(name, digest.hexdigest())
    print(
        "one node",
        sum(isinstance(e, Data) for e in events),
        "data",
        sum(isinstance(e, Watermark) for e in events),
        "watermarks",
        len(sink.tables),
        "writes",
    )


if __name__ == "__main__":
    with TemporaryDirectory(dir="target") as directory:
        asyncio.run(asyncio.wait_for(check(Path(directory)), timeout=30))
