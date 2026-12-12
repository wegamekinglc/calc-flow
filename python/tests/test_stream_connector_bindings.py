from __future__ import annotations

import asyncio

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import calc_flow as cf


def _program():
    orders = cf.table_input("orders", schema=[cf.Field("qty", "int64", nullable=False)])
    return cf.Program(
        "order_projection",
        mode="stream",
        outputs={
            "adjusted": orders.with_columns(new_qty=orders["qty"] + 1).select("new_qty")
        },
    )


def _write_input(path, value):
    schema = pa.schema([pa.field("qty", pa.int64(), nullable=False)])
    pq.write_table(pa.Table.from_arrays([pa.array([value])], schema=schema), path)


def _source(path):
    return cf.io.stream_source(
        "file",
        "2.0.0",
        format=("parquet", "1"),
        options={"path": str(path), "format": "parquet"},
    )


def _sink(path):
    return cf.io.stream_sink(
        "file",
        "2.0.0",
        format=("parquet", "1"),
        options={"path": str(path), "output": "selected"},
        delivery="exactly_once",
    )


def test_stream_connector_yields_logical_output_with_owned_runner(tmp_path):
    path = tmp_path / "orders.parquet"
    _write_input(path, 4)
    program = _program()

    async def consume():
        inputs = {"orders": _source(path)}
        result = program.stream(inputs)
        inputs.clear()
        async with result:
            return [(event.name, event.table.to_pydict()) async for event in result]

    assert asyncio.run(consume()) == [("adjusted", {"new_qty": [5]})]


def test_stream_connector_export_and_owned_job(tmp_path):
    path = tmp_path / "orders.parquet"
    target = tmp_path / "sink"
    root = tmp_path / "state"
    _write_input(path, 4)
    program = _program()
    sources = {"orders": _source(path)}
    sinks = {"adjusted": _sink(target)}
    project = program.to_project(
        sources=sources, sinks=sinks, checkpoint_directory=root
    )
    wire = project.model_dump()
    assert wire["sources"][0]["binding"] == "input"
    assert wire["sinks"][0]["binding"] == "output"
    plan = cf.Runtime().compile_stream_project(project.canonical_json())
    assert plan.source_binding_ids == ("input",)
    assert plan.sink_binding_ids == ("output",)

    async def start():
        pending = program.start_stream_async(sources, sinks, checkpoint_directory=root)
        sources.clear()
        sinks.clear()
        job = await pending
        try:
            assert (await job.wait_async()).state == "completed"
            assert job.status()["delivery"]["output"]["effective"] == "exactly_once"
        finally:
            await job.cancel_async()

        restored = await cf.StreamingRunner(plan).start_async()
        try:
            assert (await restored.wait_async()).state == "completed"
        finally:
            await restored.cancel_async()

    asyncio.run(start())
    parts = tuple(target.rglob("*.parquet"))
    assert len(parts) == 1
    assert pq.ParquetFile(parts[0]).read().to_pydict() == {"new_qty": [5]}


def test_stream_connector_break_awaits_runner_cancellation(tmp_path):
    path = tmp_path / "orders"
    path.mkdir()
    for index in range(8):
        _write_input(path / f"{index}.parquet", index)

    async def stop_after_first():
        async with _program().stream({"orders": _source(path)}) as results:
            assert (
                results.job.status()["delivery"]["output"]["effective"] == "best_effort"
            )
            async for event in results:
                assert event.table.to_pydict() == {"new_qty": [1]}
                break
        return await results.job.wait_async()

    assert asyncio.run(stop_after_first()).state == "cancelled"


def test_stream_connector_cannot_mix_native_and_host_ingress(tmp_path):
    one = cf.table_input("one", schema=[cf.Field("qty", "int64")])
    two = cf.table_input("two", schema=[cf.Field("qty", "int64")])
    program = cf.Program("mix", mode="stream", outputs={"a": one, "b": two})
    with pytest.raises(ValueError, match="all dynamic inputs"):
        program.stream({"one": _source(tmp_path / "missing.parquet"), "two": []})
