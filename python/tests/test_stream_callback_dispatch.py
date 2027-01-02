from __future__ import annotations

import asyncio
import inspect
from contextvars import ContextVar

import pyarrow as pa
import pytest

import calc_flow as cf
import calc_flow.stream as stream_module


def test_native_coroutines_skip_general_awaitable_inspection(monkeypatch) -> None:
    from calc_flow._stream_inputs import _IterableSource

    callbacks = {
        _IterableSource.next.__code__,
        stream_module._QueueSink.write.__code__,
        cf.SourceBinding._native_next.__code__,
        cf.SinkBinding._native_write.__code__,
    }
    inspected: list[str] = []
    original_awaitable = inspect.isawaitable
    original_coroutine = inspect.iscoroutine

    def observe(original, value):
        code = getattr(value, "cr_code", None)
        if code in callbacks:
            inspected.append(code.co_name)
        return original(value)

    monkeypatch.setattr(
        inspect, "isawaitable", lambda v: observe(original_awaitable, v)
    )
    monkeypatch.setattr(
        inspect, "iscoroutine", lambda v: observe(original_coroutine, v)
    )

    # The probes must also recognize the direct path used without a task factory.
    for callback in (
        _IterableSource.next(None),
        stream_module._QueueSink.write(None, None),
    ):
        try:
            assert inspect.isawaitable(callback)
            assert inspect.iscoroutine(callback)
        finally:
            callback.close()
    assert inspected == ["next", "next", "write", "write"]
    inspected.clear()

    async def run():
        table = pa.table({"value": [1, 2]})
        source = cf.table_input("events", schema=table.schema)

        async def batches():
            for _ in range(3):
                yield table

        async with source.select(output=source["value"] + 1).stream(
            batches(), config=cf.StreamRuntimeConfig(checkpointing=False)
        ) as results:
            output = [table async for table in results]
        assert [t["output"].to_pylist() for t in output] == [[2, 3]] * 3
        assert table["value"].to_pylist() == [1, 2]

    asyncio.run(run())
    assert inspected == []


def test_coroutine_dispatch_preserves_task_factory_and_context() -> None:
    value = ContextVar("callback-context", default="caller")
    created: list[str] = []

    def factory(loop, coroutine, **kwargs):
        created.append(coroutine.cr_code.co_name)
        return asyncio.Task(coroutine, loop=loop, **kwargs)

    async def batches():
        for item in range(3):
            assert value.get() == "caller"
            value.set("callback")
            yield pa.table({"value": [item]})

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_task_factory(factory)
        try:
            source = cf.table_input("events", schema=pa.schema([("value", pa.int64())]))
            async with source.stream(
                batches(), config=cf.StreamRuntimeConfig(checkpointing=False)
            ) as results:
                output = [table["value"].to_pylist() async for table in results]
            assert output == [[0], [1], [2]]
            assert value.get() == "caller"
        finally:
            loop.set_task_factory(None)

    asyncio.run(run())
    assert "_native_next" in created
    assert "_native_write" in created


def test_sink_callback_error_releases_stream_resources(monkeypatch) -> None:
    closed: list[bool] = []

    async def batches():
        try:
            while True:
                yield pa.table({"value": [1]})
        finally:
            closed.append(True)

    async def fail(sink, batch):
        raise ValueError("sink dispatch failed")

    monkeypatch.setattr(stream_module._QueueSink, "write", fail)

    async def run():
        before = asyncio.all_tasks()
        source = cf.table_input("events", schema=pa.schema([("value", pa.int64())]))
        results = source.stream(
            batches(), config=cf.StreamRuntimeConfig(checkpointing=False)
        )
        with pytest.raises(cf.StreamingRuntimeError):
            async with results:
                await results.__anext__()
        assert closed == [True]
        assert results.job.status()["task_count"] == 0
        assert asyncio.all_tasks() == before

    asyncio.run(run())


def _caller_name() -> str:
    import sys

    try:
        return sys._getframe(2).f_code.co_name
    except ValueError:
        return "root"


class _DirectSource:
    def __init__(
        self,
        events: list[object],
        schema: pa.Schema,
        *,
        callers: list[str] | None = None,
        suspend: bool = False,
    ) -> None:
        self._events = events
        self._schema = schema
        self._callers = callers
        self._suspend = suspend
        self._index = 0

    def capabilities(self) -> cf.SourceCapabilities:
        return cf.SourceCapabilities(
            cf.ReplayPositioning.EXACT_PAUSE_REPORT_AND_SEEK,
            cf.SourceDeliveryCapability.LOSSLESS,
            16,
            1 << 20,
            schema=self._schema,
            native_watermarks=cf.NativeWatermarkCapability.EMITS_NATIVE,
        )

    async def open(self, cursor: cf.Cursor | None) -> None:
        self._index = 0

    async def next(self) -> object:
        if self._suspend:
            import gc

            await asyncio.sleep(0)
            gc.collect()
        if self._callers is not None:
            self._callers.append(f"next:{_caller_name()}")
        event = self._events[self._index]
        self._index += 1
        return event

    async def close(self) -> None:
        return None


class _DirectSink:
    def __init__(
        self,
        *,
        callers: list[str] | None = None,
        suspend: bool = False,
        fail: bool = False,
    ) -> None:
        self._callers = callers
        self._suspend = suspend
        self._fail = fail
        self.tables: list[pa.Table] = []

    async def open(self) -> None:
        return None

    async def write(self, batch: cf.Batch) -> None:
        if self._suspend:
            await asyncio.sleep(0)
        if self._callers is not None:
            self._callers.append(f"write:{_caller_name()}")
        if self._fail:
            raise ValueError("direct sink failed")
        self.tables.append(batch.to_pyarrow())

    async def close(self) -> None:
        return None


def _compile_direct_plan(schema: pa.Schema, name: str):
    src = cf.table_input("events", schema=schema)
    return cf.Program(
        name,
        mode="stream",
        inputs=(src,),
        outputs=(("out", src.select(output=src["value"] + 1)),),
    ).compile_stream(cf.Runtime())


async def _run_direct_job(
    schema: pa.Schema, name: str, source: _DirectSource, sink: _DirectSink
) -> cf.JobOutcome:
    job = await cf.StreamingRunner(
        _compile_direct_plan(schema, name),
        {"input": cf.SourceBinding(source)},
        {"output": [cf.SinkBinding.ordinary("s", sink)]},
        None,
        config=cf.StreamRuntimeConfig(checkpointing=False),
    ).start_async()
    return await job.wait_async()


def test_direct_binding_dispatch_skips_native_wrapper_coroutines() -> None:
    from datetime import datetime, timezone

    table = pa.table({"value": [10, 20]})
    callers: list[str] = []
    events: list[object] = [
        cf.Data(
            cf.Batch.from_pyarrow(table),
            cf.Cursor(b"\x00\x01", {"rows": 2, "tag": "a", "nested": [1]}),
        ),
        cf.Watermark(datetime(2025, 1, 1, tzinfo=timezone.utc)),
        cf.Idle(),
        None,
    ]
    source = _DirectSource(events, table.schema, callers=callers)
    sink = _DirectSink(callers=callers)
    outcome = asyncio.run(
        _run_direct_job(table.schema, "direct-dispatch", source, sink)
    )
    assert outcome.state == "completed"
    assert [t["output"].to_pylist() for t in sink.tables] == [[11, 21]]
    assert all(caller != "next:_native_next" for caller in callers), callers
    assert all(caller != "write:_native_write" for caller in callers), callers


def test_direct_binding_dispatch_handles_suspension_errors_and_source_ids() -> None:
    table = pa.table({"value": [5]})
    good_events: list[object] = [
        cf.Data(
            cf.Batch.from_pyarrow(table),
            cf.Cursor(b"\x01", {"rows": 1}, source_id="input"),
        ),
        None,
    ]

    async def run() -> None:
        sink = _DirectSink(suspend=True)
        ok_outcome = await _run_direct_job(
            table.schema,
            "direct-suspended",
            _DirectSource(good_events, table.schema, suspend=True),
            sink,
        )
        assert ok_outcome.state == "completed"
        assert [t["output"].to_pylist() for t in sink.tables] == [[6]]

        foreign_sink = _DirectSink()
        foreign = cf.Data(
            cf.Batch.from_pyarrow(table),
            cf.Cursor(b"\x01", {"rows": 1}, source_id="foreign"),
        )
        rejected = await _run_direct_job(
            table.schema,
            "direct-foreign-cursor",
            _DirectSource([foreign, None], table.schema),
            foreign_sink,
        )
        assert rejected.state == "failed"
        assert any(
            error.component_kind == "source" and error.component_id == "input"
            for error in rejected.errors
        )
        assert foreign_sink.tables == []

        bad_outcome = await _run_direct_job(
            table.schema,
            "direct-bad-event",
            _DirectSource(["bad-event"], table.schema, suspend=True),
            _DirectSink(suspend=True),
        )
        assert bad_outcome.state == "recovery_required"
        assert any(
            err.component_kind == "source" and err.component_id == "input"
            for err in bad_outcome.errors
        )

        fail_outcome = await _run_direct_job(
            table.schema,
            "direct-fail-sink",
            _DirectSource(good_events, table.schema, suspend=True),
            _DirectSink(suspend=True, fail=True),
        )
        assert fail_outcome.state == "recovery_required"
        assert any(
            err.component_kind == "sink" and err.component_id == "s"
            for err in fail_outcome.errors
        )

    asyncio.run(run())
