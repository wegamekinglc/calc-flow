from __future__ import annotations

import asyncio
import inspect
from contextvars import ContextVar

import pyarrow as pa
import pytest

import calc_flow as cf
import calc_flow.stream as stream_module


def test_native_coroutines_skip_general_awaitable_inspection(monkeypatch) -> None:
    inspected: list[str] = []
    original_awaitable = inspect.isawaitable
    original_coroutine = inspect.iscoroutine

    def observe(original, value):
        code = getattr(value, "cr_code", None)
        if code is not None and code.co_name in ("_native_next", "_native_write"):
            inspected.append(code.co_name)
        return original(value)

    monkeypatch.setattr(
        inspect, "isawaitable", lambda v: observe(original_awaitable, v)
    )
    monkeypatch.setattr(
        inspect, "iscoroutine", lambda v: observe(original_coroutine, v)
    )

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


def test_direct_binding_dispatch_skips_native_wrapper_coroutines() -> None:
    import sys
    from datetime import datetime, timezone

    table = pa.table({"value": [10, 20]})
    callers: list[str] = []
    received: list[pa.Table] = []

    class DirectSource:
        def __init__(self) -> None:
            self._events = [
                cf.Data(
                    cf.Batch.from_pyarrow(table),
                    cf.Cursor(b"\x00\x01", {"rows": 2, "tag": "a", "nested": [1]}),
                ),
                cf.Watermark(datetime(2025, 1, 1, tzinfo=timezone.utc)),
                cf.Idle(),
                None,
            ]
            self._index = 0

        def capabilities(self) -> cf.SourceCapabilities:
            return cf.SourceCapabilities(
                cf.ReplayPositioning.EXACT_PAUSE_REPORT_AND_SEEK,
                cf.SourceDeliveryCapability.LOSSLESS,
                16,
                1 << 20,
                schema=table.schema,
                native_watermarks=cf.NativeWatermarkCapability.EMITS_NATIVE,
            )

        async def open(self, cursor: cf.Cursor | None) -> None:
            self._index = 0

        async def next(self) -> cf.Data | cf.Watermark | cf.Idle | None:
            try:
                caller = sys._getframe(1).f_code.co_name
            except ValueError:
                caller = "root"
            callers.append(f"next:{caller}")
            event = self._events[self._index]
            self._index += 1
            return event

        async def close(self) -> None:
            return None

    class DirectSink:
        async def open(self) -> None:
            return None

        async def write(self, batch: cf.Batch) -> None:
            try:
                caller = sys._getframe(1).f_code.co_name
            except ValueError:
                caller = "root"
            callers.append(f"write:{caller}")
            received.append(batch.to_pyarrow())

        async def close(self) -> None:
            return None

    async def run() -> None:
        src = cf.table_input("events", schema=table.schema)
        plan = cf.Program(
            "direct-dispatch",
            mode="stream",
            inputs=(src,),
            outputs=(("out", src.select(output=src["value"] + 1)),),
        ).compile_stream(cf.Runtime())
        job = await cf.StreamingRunner(
            plan,
            {"input": cf.SourceBinding(DirectSource())},
            {"output": [cf.SinkBinding.ordinary("direct", DirectSink())]},
            None,
            config=cf.StreamRuntimeConfig(checkpointing=False),
        ).start_async()
        assert (await job.wait_async()).state == "completed"

    asyncio.run(run())
    assert [t["output"].to_pylist() for t in received] == [[11, 21]]
    assert all(caller != "next:_native_next" for caller in callers), callers
    assert all(caller != "write:_native_write" for caller in callers), callers


def test_direct_binding_dispatch_handles_suspension_errors_and_source_ids() -> None:
    import gc

    table = pa.table({"value": [5]})

    class SuspendedSource:
        def __init__(self, events: list[object]) -> None:
            self._events = events
            self._index = 0

        def capabilities(self) -> cf.SourceCapabilities:
            return cf.SourceCapabilities(
                cf.ReplayPositioning.EXACT_PAUSE_REPORT_AND_SEEK,
                cf.SourceDeliveryCapability.LOSSLESS,
                16,
                1 << 20,
                schema=table.schema,
                native_watermarks=cf.NativeWatermarkCapability.EMITS_NATIVE,
            )

        async def open(self, cursor: cf.Cursor | None) -> None:
            self._index = 0

        async def next(self) -> object:
            await asyncio.sleep(0)
            gc.collect()
            event = self._events[self._index]
            self._index += 1
            return event

        async def close(self) -> None:
            return None

    class SuspendedSink:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.tables: list[pa.Table] = []

        async def open(self) -> None:
            return None

        async def write(self, batch: cf.Batch) -> None:
            await asyncio.sleep(0)
            if self.fail:
                raise ValueError("direct sink failed")
            self.tables.append(batch.to_pyarrow())

        async def close(self) -> None:
            return None

    def compile_plan():
        src = cf.table_input("events", schema=table.schema)
        return cf.Program(
            "direct-suspended",
            mode="stream",
            inputs=(src,),
            outputs=(("out", src.select(output=src["value"] + 1)),),
        ).compile_stream(cf.Runtime())

    async def run() -> None:
        sink = SuspendedSink()
        good_events = [
            cf.Data(
                cf.Batch.from_pyarrow(table),
                cf.Cursor(b"\x01", {"rows": 1}, source_id="input"),
            ),
            None,
        ]
        job = await cf.StreamingRunner(
            compile_plan(),
            {"input": cf.SourceBinding(SuspendedSource(good_events))},
            {"output": [cf.SinkBinding.ordinary("s", sink)]},
            None,
            config=cf.StreamRuntimeConfig(checkpointing=False),
        ).start_async()
        assert (await job.wait_async()).state == "completed"
        assert [t["output"].to_pylist() for t in sink.tables] == [[6]]

        bad_job = await cf.StreamingRunner(
            compile_plan(),
            {"input": cf.SourceBinding(SuspendedSource(["bad-event"]))},
            {"output": [cf.SinkBinding.ordinary("s", SuspendedSink())]},
            None,
            config=cf.StreamRuntimeConfig(checkpointing=False),
        ).start_async()
        bad_outcome = await bad_job.wait_async()
        assert bad_outcome.state == "recovery_required"
        assert any(
            err.component_kind == "source" and err.component_id == "input"
            for err in bad_outcome.errors
        )

        fail_sink_job = await cf.StreamingRunner(
            compile_plan(),
            {"input": cf.SourceBinding(SuspendedSource(good_events))},
            {"output": [cf.SinkBinding.ordinary("s", SuspendedSink(fail=True))]},
            None,
            config=cf.StreamRuntimeConfig(checkpointing=False),
        ).start_async()
        fail_outcome = await fail_sink_job.wait_async()
        assert fail_outcome.state == "recovery_required"
        assert any(
            err.component_kind == "sink" and err.component_id == "s"
            for err in fail_outcome.errors
        )

    asyncio.run(run())
