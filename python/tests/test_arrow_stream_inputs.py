from __future__ import annotations

import asyncio
import gc
import weakref
from collections import UserList
from datetime import timedelta

import pyarrow as pa
import pytest

import calc_flow as cf
import calc_flow.stream as stream_module
from calc_flow._stream_inputs import _IterableSource


def test_arrow_source_binding_streams_bounded_materialized_input() -> None:
    data = pa.table({"value": list(range(9))})
    source = cf.table_input("events", schema=data.schema)
    binding = cf.SourceBinding.from_arrow(data, budget=cf.EdgeBudget(2, 1024))

    async def run() -> None:
        async with source.stream(binding) as results:
            tables = [table async for table in results]
        assert pa.concat_tables(tables).equals(data)
        assert all(table.num_rows <= 2 for table in tables)
        assert results.job.status()["task_count"] == 0

    asyncio.run(run())


def test_materialized_stream_accepts_explicit_five_million_row_budget() -> None:
    rows = 5_000_000
    data = pa.table({"value": pa.nulls(rows, type=pa.int8())})
    source = cf.table_input("events", schema=data.schema)
    config = cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(rows, 8 << 20))

    async def run() -> None:
        async with source.stream(data, config=config) as results:
            tables = [table async for table in results]
        assert len(tables) == 1
        assert tables[0].equals(data)
        assert results.job.status()["state"] == "completed"
        assert results.job.status()["task_count"] == 0

    asyncio.run(run())


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("kind", ["chunks", "slice", "record", "empty"])
def test_materialized_stream_matches_iterable_without_python_source_calls(
    monkeypatch, named, kind
) -> None:
    field = pa.field("value", pa.int64(), metadata={b"unit": b"count"})
    schema = pa.schema([field], metadata={b"origin": b"caller"})
    data = pa.Table.from_batches(
        [
            pa.record_batch([[1, 2]], schema=schema),
            pa.record_batch([[3]], schema=schema),
        ]
    )
    if kind == "slice":
        data = data.slice(1)
    elif kind == "record":
        data = data.to_batches()[0]
    elif kind == "empty":
        data = data.slice(0, 0)
    before = data.to_pydict(), data.schema
    source = cf.table_input("events", schema=data.schema)
    output = source.select(doubled=source["value"] * 2)
    owner = (
        cf.Program("arrow", engine="streaming", outputs={"result": output})
        if named
        else output
    )
    calls = 0
    original = _IterableSource.next

    async def counted(self):
        nonlocal calls
        calls += 1
        return await original(self)

    monkeypatch.setattr(_IterableSource, "next", counted)

    async def feed():
        yield data

    async def collect(value):
        inputs = {"events": value} if named else value
        async with owner.stream(inputs) as results:
            tables = [event.table if named else event async for event in results]
        assert results.job.status()["state"] == "completed"
        assert results.job.status()["task_count"] == 0
        return pa.concat_tables(tables)

    expected = asyncio.run(collect(feed()))
    assert calls == 2  # data and EOF
    calls = 0
    actual = asyncio.run(collect(data))
    assert calls == 0
    assert actual.equals(expected, check_metadata=True)
    assert (data.to_pydict(), data.schema) == before


def test_materialized_sequence_streams_without_python_source_calls(
    monkeypatch,
) -> None:
    schema = pa.schema([pa.field("value", pa.int64())])
    batches = [
        pa.record_batch([[1, 2]], schema=schema),
        pa.record_batch([[3]], schema=schema),
    ]
    source = cf.table_input("events", schema=schema)
    output = source.select(doubled=source["value"] * 2)
    calls = 0
    original = _IterableSource.next

    async def counted(self):
        nonlocal calls
        calls += 1
        return await original(self)

    monkeypatch.setattr(_IterableSource, "next", counted)

    async def feed():
        for batch in batches:
            yield batch

    async def collect(value):
        async with output.stream(value) as results:
            tables = [table async for table in results]
        assert results.job.status()["state"] == "completed"
        assert results.job.status()["task_count"] == 0
        return tables

    expected = asyncio.run(collect(feed()))
    assert calls > 0
    calls = 0
    actual = asyncio.run(collect(batches))
    assert calls == 0
    assert len(actual) == len(batches)
    assert pa.concat_tables(actual).equals(pa.concat_tables(expected))
    assert [batch.to_pydict() for batch in batches] == [
        {"value": [1, 2]},
        {"value": [3]},
    ]


def test_materialized_sequence_rejects_invalid_input() -> None:
    schema = pa.schema([("value", pa.int64())])
    source = cf.table_input("events", schema=schema)

    async def rejects(value, error, match):
        with pytest.raises(error, match=match):
            async with source.stream(value):
                pass

    asyncio.run(rejects([], ValueError, "must not be empty"))
    asyncio.run(
        rejects(
            [pa.table({"value": [1]}, schema=schema), pa.table({"value": ["x"]})],
            ValueError,
            "declared Arrow schema",
        )
    )
    asyncio.run(rejects([1, 2], TypeError, "materialized sequence"))


def _materialized_records(zero_columns: bool) -> list[pa.RecordBatch]:
    records = [
        pa.record_batch([pa.array(range(count), type=pa.int64())], names=["value"])
        for count in (2, 0, 3, 0)
    ]
    if zero_columns:
        records = [record.select([]) for record in records]
    return [
        record.replace_schema_metadata({b"origin": b"caller"}) for record in records
    ]


@pytest.mark.parametrize("zero_columns", [False, True])
def test_materialized_sequence_preserves_rows_and_empty_record_boundaries(
    zero_columns,
) -> None:
    records = _materialized_records(zero_columns)
    supplied = [
        records[0],
        pa.Table.from_batches([records[1]]),
        cf.Batch.from_pyarrow(records[2]),
        records[3],
    ]
    source = cf.table_input("events", schema=records[0].schema)
    output = source.select(one=cf.lit(1))

    async def run():
        async with output.stream(supplied) as results:
            tables = [table async for table in results]
        assert results.job.status()["task_count"] == 0
        return tables

    tables = asyncio.run(run())
    assert [table.num_rows for table in tables] == [2, 0, 3, 0]
    assert [value for table in tables for value in table["one"].to_pylist()] == [1] * 5
    assert [record.num_rows for record in records] == [2, 0, 3, 0]
    assert all(record.schema.metadata == {b"origin": b"caller"} for record in records)


@pytest.mark.parametrize("named", [False, True])
def test_materialized_sequence_captures_items_before_context_entry(named) -> None:
    first = pa.table({"value": [1, 2]})
    second = pa.table({"value": [3]})
    supplied = [first, second]
    source = cf.table_input("events", schema=first.schema)
    if named:
        owner = cf.Program("capture", engine="streaming", outputs={"result": source})
        results = owner.stream({"events": supplied})
    else:
        results = source.stream(supplied)
    supplied[:] = [pa.table({"value": [99]})]

    async def run():
        async with results:
            return [event.table if named else event async for event in results]

    tables = asyncio.run(run())
    assert [table.num_rows for table in tables] == [2, 1]
    assert pa.concat_tables(tables).to_pydict() == {"value": [1, 2, 3]}
    assert supplied[0].to_pydict() == {"value": [99]}


@pytest.mark.parametrize("strict", ["latest_relation", "portability"])
def test_strict_program_stream_captures_mutable_sequence_before_context_entry(
    strict,
) -> None:
    first = pa.table({"value": [1, 2]})
    supplied = UserList([first, pa.table({"value": [3]})])
    source = cf.table_input("events", schema=first.schema)
    program = cf.Program("capture", mode="stream", outputs={"result": source})
    options = {}
    if strict == "latest_relation":
        program = program.with_update_semantics("latest_relation")
    else:
        options["portability"] = cf.PortabilityRequest(
            comparison="per_batch",
            history="current_batch",
            cutoff="batch_boundary",
        )
    results = program.stream({"events": supplied}, **options)
    supplied[:] = [pa.table({"value": [99]})]

    async def run():
        async with results:
            return [event.table async for event in results]

    tables = asyncio.run(run())
    assert pa.concat_tables(tables).to_pydict() == {"value": [1, 2, 3]}


def test_materialized_stream_delivers_results_without_python_sink_calls(
    monkeypatch,
) -> None:
    data = pa.table({"value": list(range(9))})
    source = cf.table_input("events", schema=data.schema)

    async def unexpected_write(self, batch):
        raise AssertionError(
            "materialized results must not cross the Python sink bridge"
        )

    monkeypatch.setattr(cf.SinkBinding, "_native_write", unexpected_write)

    async def run() -> None:
        config = cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(2, 1024))
        async with source.stream(data, config=config) as results:
            tables = [table async for table in results]
        assert pa.concat_tables(tables).equals(data)
        assert results.job.status()["task_count"] == 0

    asyncio.run(run())


def test_materialized_named_results_preserve_names_and_per_output_order() -> None:
    data = pa.table({"value": list(range(5))})
    source = cf.table_input("events", schema=data.schema)
    program = cf.Program(
        "native-results",
        engine="streaming",
        outputs={
            "double": source.select(doubled=source["value"] * 2),
            "original": source,
        },
    )

    async def run() -> None:
        values = {"double": [], "original": []}
        config = cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(2, 1024))
        async with program.stream({"events": data}, config=config) as results:
            async for event in results:
                values[event.name].extend(event.table.column(0).to_pylist())
        assert values == {
            "double": [0, 2, 4, 6, 8],
            "original": list(range(5)),
        }
        assert results.job.status()["task_count"] == 0

    asyncio.run(run())


class _DelayedResultQueue:
    def __init__(self, data: pa.Table) -> None:
        self.data = data
        self.reading = asyncio.Event()
        self.deliver = asyncio.Event()
        self.read_calls = 0
        self.close_calls = 0

    async def wait_for_delivery(self) -> None:
        self.read_calls += 1
        self.reading.set()
        await self.deliver.wait()

    async def close_async(self) -> None:
        self.close_calls += 1


class _TableQueue(_DelayedResultQueue):
    def try_next_table(self) -> None:
        return None

    async def next_table_async(self) -> tuple[str, pa.Table]:
        await self.wait_for_delivery()
        return "result", self.data


class _BatchQueue(_DelayedResultQueue):
    def try_next(self) -> None:
        return None

    async def next_async(self) -> tuple[str, cf.Batch]:
        await self.wait_for_delivery()
        return "result", cf.Batch.from_pyarrow(self.data)


@pytest.mark.parametrize(
    "queue_type", [_TableQueue, _BatchQueue], ids=["table", "batch"]
)
@pytest.mark.parametrize("named", [False, True], ids=["expression", "program"])
def test_native_result_wait_preserves_delivery_when_job_finishes_first(
    monkeypatch,
    queue_type: type[_DelayedResultQueue],
    named: bool,
) -> None:
    async def run() -> None:
        data = pa.table({"value": [1, 2]})
        source = cf.table_input("events", schema=data.schema)
        if named:
            program = cf.Program("tail", mode="stream", outputs={"result": source})
            results = program.stream({"events": data})
        else:
            results = source.stream(data)
        queue = queue_type(data)

        async def finish_job() -> None:
            await queue.reading.wait()

        async def start() -> None:
            results._job = object()
            results._native_queue = queue
            results._waiter = asyncio.create_task(finish_job())

        monkeypatch.setattr(stream_module, "_ArrowResultQueue", _TableQueue)
        monkeypatch.setattr(results, "_start", start)
        async with results:
            iterator = results.__aiter__()
            pending = asyncio.create_task(iterator.__anext__())
            await results._waiter
            assert not pending.done()
            assert queue.close_calls == 0
            queue.deliver.set()
            output = await pending
            if named:
                assert isinstance(output, cf.StreamOutput)
                assert output.name == "result"
                output = output.table
            assert output.equals(data)
            for _ in range(2):
                with pytest.raises(StopAsyncIteration):
                    await iterator.__anext__()
                assert queue.close_calls == 1
        with pytest.raises(StopAsyncIteration):
            await iterator.__anext__()
        assert queue.read_calls == 1
        assert queue.close_calls == 1
        assert pending.done() and not pending.cancelled()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_materialized_stream_obeys_visible_byte_budget() -> None:
    data = pa.table({"value": ["a" * 10, "b" * 10, None, "c" * 10]})
    source = cf.table_input("events", schema=data.schema)
    config = cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(10, 32))

    async def run():
        async with source.stream(data, config=config) as results:
            tables = [table async for table in results]
        assert pa.concat_tables(tables).equals(data)
        assert len(tables) > 1
        assert all(table.nbytes <= 32 for table in tables)

    asyncio.run(run())


def test_materialized_stream_rejects_oversized_row_and_reaps_tasks() -> None:
    data = pa.table({"value": ["too large"]})
    source = cf.table_input("events", schema=data.schema)
    config = cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(10, 4))

    async def run():
        results = source.stream(data, config=config)
        with pytest.raises(cf.StreamingRuntimeError):
            async with results:
                _ = [table async for table in results]
        assert results.job.status()["task_count"] == 0

    asyncio.run(run())


def _temporal(data):
    return cf.table_input(
        "events",
        schema=data.schema,
        entity_by=("symbol",),
        event_time="ts",
        sequence_by=("ts",),
    )


@pytest.mark.parametrize("times", [[2, 1], [1, None]])
def test_materialized_default_time_policy_rejects_disorder_and_null(times) -> None:
    data = pa.table(
        {
            "symbol": ["a", "a"],
            "ts": pa.array(times, type=pa.timestamp("us", tz="UTC")),
            "price": [1.0, 2.0],
        }
    )
    source = _temporal(data)
    config = cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(1, 1024))

    async def run():
        results = source.stream(data, config=config)
        with pytest.raises(cf.StreamingRuntimeError):
            async with results:
                _ = [table async for table in results]
        assert results.job.status()["task_count"] == 0

    asyncio.run(run())


@pytest.mark.parametrize("ordered", [False, True])
def test_materialized_time_policy_matches_iterable_at_eof(ordered) -> None:
    data = pa.table(
        {
            "symbol": ["a", "a", "a"],
            "ts": pa.array(
                [1, 2, 3] if ordered else [2, 1, 3], type=pa.timestamp("us", tz="UTC")
            ),
            "price": [2.0, 1.0, 3.0],
        }
    )
    data = data.cast(
        pa.schema(
            [
                field.with_nullable(False) if field.name in ("symbol", "ts") else field
                for field in data.schema
            ]
        )
    )
    source = _temporal(data)
    output = source.select(previous=cf.ts.lag(source["price"]))
    policy = (
        None
        if ordered
        else cf.BoundedOutOfOrderness(
            "ts", timedelta(microseconds=2), timedelta(milliseconds=1)
        )
    )

    async def feed():
        yield data

    async def collect(value):
        async with output.stream(value, watermarks=policy) as results:
            return pa.concat_tables([table async for table in results])

    assert asyncio.run(collect(data)).equals(asyncio.run(collect(feed())))


def test_materialized_input_is_bounded_when_consumer_stops_and_cancelled() -> None:
    data = pa.table({"value": list(range(1000))})
    source = cf.table_input("events", schema=data.schema)
    config = cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(1, 1024))

    async def run():
        results = source.stream(data, config=config)
        async with results:
            await results.__anext__()
            await asyncio.sleep(0.05)
            status = results.job.status()
            assert sum(item["data_batches"] for item in status["sources"].values()) < 20
            # The caller has consumed one result and the queue can hold one more.
            assert (
                sum(item["delivered_batches"] for item in status["sinks"].values()) <= 2
            )
        assert results.job.status()["state"] == "cancelled"
        assert results.job.status()["task_count"] == 0
        await results.aclose()

    asyncio.run(run())


def test_materialized_input_rejects_reader_and_source_watermarks() -> None:
    data = pa.table({"value": [1]})
    with pytest.raises(TypeError, match="Table, RecordBatch"):
        cf.SourceBinding.from_arrow(data.to_reader())
    with pytest.raises(ValueError, match="cannot emit native watermarks"):
        cf.SourceBinding.from_arrow(
            data, watermark_policy=cf.SourceProvidedWatermarks()
        )
    source = cf.table_input("events", schema=pa.schema([("other", pa.int64())]))

    async def run():
        with pytest.raises(ValueError, match="declared Arrow schema"):
            async with source.stream(data):
                pass

    asyncio.run(run())


@pytest.fixture
def materialized_join():
    schema = pa.schema(
        [
            pa.field("key", pa.int64(), nullable=False),
            pa.field("ts", pa.timestamp("us", tz="UTC"), nullable=False),
            pa.field("value", pa.int64()),
        ]
    )
    inputs = {
        name: pa.Table.from_batches(
            pa.table(
                {
                    "key": list(range(64)),
                    "ts": list(range(64)),
                    "value": list(range(offset, offset + 64)),
                },
                schema=schema,
            ).to_batches(max_chunksize=8)
        )
        for name, offset in (("left", 0), ("right", 100))
    }
    left, right = (
        cf.table_input(
            name,
            schema=schema,
            entity_by=("key",),
            event_time="ts",
            sequence_by=("ts",),
        )
        for name in inputs
    )
    joined = cf.table.stream_join(
        left,
        right,
        left_keys=["key"],
        right_keys=["key"],
        left_event_time="ts",
        right_event_time="ts",
        bounds=cf.JoinTimeBounds(timedelta(0), timedelta(0)),
        limits=cf.JoinStateLimits(1024, 16 << 20, 4096),
        left_prefix="l",
        right_prefix="r",
    )
    program = cf.Program(
        "arrow-join",
        engine="streaming",
        outputs={
            "result": joined.select(
                key=joined["l__key"],
                left=joined["l__value"],
                right=joined["r__value"],
            )
        },
    )
    expected = pa.table(
        {
            "key": list(range(64)),
            "left": list(range(64)),
            "right": list(range(100, 164)),
        },
        schema=pa.schema(
            [
                pa.field("key", pa.int64(), nullable=False),
                pa.field("left", pa.int64()),
                pa.field("right", pa.int64()),
            ]
        ),
    )
    return program, inputs, expected


async def _join_records(data):
    for record in data.to_batches():
        yield record


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_materialized_join_matches_full_oracle(side, materialized_join, monkeypatch):
    program, inputs, expected = materialized_join
    # Copy the chunked Arrow inputs without converting timestamps to Python.
    before = {name: data.combine_chunks() for name, data in inputs.items()}
    calls = 0
    original = _IterableSource.next

    async def counted(self):
        nonlocal calls
        calls += 1
        return await original(self)

    monkeypatch.setattr(_IterableSource, "next", counted)
    bound = (
        inputs
        if side == "candidate"
        else {name: _join_records(data) for name, data in inputs.items()}
    )

    async def collect():
        async with program.stream(
            bound,
            config=cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(8, 1 << 20)),
            watermarks={name: cf.DisabledWatermarks() for name in inputs},
        ) as results:
            tables = [event.table async for event in results]
        assert results.job.status()["state"] == "completed"
        assert results.job.status()["task_count"] == 0
        return pa.concat_tables(tables).sort_by("key")

    assert asyncio.run(collect()).equals(expected, check_metadata=True)
    assert calls == (0 if side == "candidate" else 18)
    assert inputs.keys() == before.keys()
    for name, data in inputs.items():
        assert data.equals(before[name], check_metadata=True), name


def test_join_exports_each_prepared_input_batch_once(materialized_join, monkeypatch):
    program, inputs, expected = materialized_join
    left = [cf.Batch.from_pyarrow(record) for record in inputs["left"].to_batches()]
    right = cf.Batch.from_pyarrow(
        inputs["right"].replace_schema_metadata({b"source": b"dimension"}),
        metadata={"sequence": 7},
    )
    exports = {id(batch): 0 for batch in [*left, right]}
    to_pyarrow = cf.Batch.to_pyarrow

    def count_exports(batch):
        if id(batch) in exports:
            exports[id(batch)] += 1
        return to_pyarrow(batch)

    monkeypatch.setattr(cf.Batch, "to_pyarrow", count_exports)

    async def events():
        for batch in left:
            yield batch

    async def run():
        async with program.stream(
            {"left": events(), "right": right},
            watermarks={name: cf.DisabledWatermarks() for name in inputs},
            config=cf.StreamRuntimeConfig(checkpointing=False),
        ) as results:
            tables = [event.table async for event in results]
        return pa.concat_tables(tables).sort_by("key")

    assert asyncio.run(run()).equals(expected, check_metadata=True)
    assert right.metadata == {"sequence": 7}
    assert list(exports.values()) == [1] * (len(left) + 1)


def test_materialized_binding_preserves_batch_metadata_and_can_be_reused() -> None:
    data = cf.Batch.from_pyarrow(
        pa.table({"a": [1, 2, 3]}), metadata={"caller": [1, 2]}
    )
    binding = cf.SourceBinding.from_arrow(data, budget=cf.EdgeBudget(1, 1024))

    class Sink:
        def __init__(self):
            self.batches = []

        async def open(self):
            pass

        async def write(self, batch):
            self.batches.append(batch)

        async def close(self):
            pass

    async def run():
        for _ in range(2):
            sink = Sink()
            runner = cf.StreamingRunner(
                cf.PipelineBuilder("arrow")
                .expression("copy", "b = a")
                .compile_stream(),
                {"input": binding},
                {"output": [cf.SinkBinding.ordinary("sink", sink)]},
                config=cf.StreamRuntimeConfig(checkpointing=False),
            )
            job = await runner.start_async()
            outcome = await job.wait_async()
            assert outcome.state == "completed"
            assert [batch.metadata for batch in sink.batches] == [data.metadata] * 3
            assert [batch.to_pyarrow()["b"].to_pylist() for batch in sink.batches] == [
                [1],
                [2],
                [3],
            ]

    asyncio.run(run())


@pytest.mark.parametrize("ending", ["eof", "failure", "cancel"])
def test_materialized_job_releases_foreign_buffer_owner(ending) -> None:
    import numpy as np

    class Owner:
        def __init__(self):
            self.values = np.arange(128, dtype=np.int64)

    owner = Owner()
    reference = weakref.ref(owner)
    buffer = pa.foreign_buffer(
        owner.values.ctypes.data, owner.values.nbytes, base=owner
    )
    array = pa.Array.from_buffers(pa.int64(), 128, [None, buffer])
    binding = cf.SourceBinding.from_arrow(
        pa.table({"a": array}), budget=cf.EdgeBudget(1, 1024)
    )

    class Sink:
        def __init__(self):
            self.entered = asyncio.Event()

        async def open(self):
            pass

        async def write(self, batch):
            self.entered.set()
            if ending == "failure":
                raise RuntimeError("sink failure")
            if ending == "cancel":
                await asyncio.Event().wait()

        async def close(self):
            pass

    sink = Sink()
    runner = cf.StreamingRunner(
        cf.PipelineBuilder("owner").expression("copy", "b = a").compile_stream(),
        {"input": binding},
        {"output": [cf.SinkBinding.ordinary("sink", sink)]},
        config=cf.StreamRuntimeConfig(checkpointing=False),
    )
    del owner, buffer, array, binding
    assert reference() is not None

    async def run():
        job = await runner.start_async()
        if ending == "cancel":
            await asyncio.wait_for(sink.entered.wait(), 5)
            outcome = await job.cancel_async()
        else:
            outcome = await job.wait_async()
        assert (
            outcome.state
            == {
                "eof": "completed",
                "failure": "recovery_required",
                "cancel": "cancelled",
            }[ending]
        )
        assert job.status()["task_count"] == 0

    asyncio.run(run())
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("ending", ["eof", "early", "unentered"])
def test_closed_materialized_results_release_input_and_queued_owners(ending) -> None:
    import numpy as np

    class Owner:
        def __init__(self):
            self.values = np.arange(128, dtype=np.int64)

    owner = Owner()
    reference = weakref.ref(owner)
    buffer = pa.foreign_buffer(
        owner.values.ctypes.data, owner.values.nbytes, base=owner
    )
    array = pa.Array.from_buffers(pa.int64(), 128, [None, buffer])
    data = pa.table({"a": array})
    source = cf.table_input("events", schema=data.schema)
    results = source.stream(
        data, config=cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(1, 1024))
    )
    del data, owner, buffer, array

    async def run():
        if ending == "unentered":
            await results.aclose()
            return
        async with results:
            if ending == "early":
                await results.__anext__()
                await asyncio.sleep(0.01)
            else:
                while True:
                    try:
                        await results.__anext__()
                    except StopAsyncIteration:
                        break
        assert results.job.status()["task_count"] == 0

    asyncio.run(run())
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("failure", ["schema", "budget"])
def test_failed_materialized_stream_start_releases_foreign_buffer_owner(
    failure,
) -> None:
    import numpy as np

    class Owner:
        def __init__(self):
            self.values = np.arange(128, dtype=np.int64)

    def make_results():
        owner = Owner()
        reference = weakref.ref(owner)
        buffer = pa.foreign_buffer(
            owner.values.ctypes.data, owner.values.nbytes, base=owner
        )
        data = pa.table({"a": pa.Array.from_buffers(pa.int64(), 128, [None, buffer])})
        schema = (
            pa.schema([("different", pa.int64())])
            if failure == "schema"
            else data.schema
        )
        source = cf.table_input("events", schema=schema)
        value = (
            cf.SourceBinding.from_arrow(data, budget=cf.EdgeBudget(2, 1024))
            if failure == "budget"
            else data
        )
        return source.stream(
            value, config=cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(1, 1024))
        ), reference

    results, reference = make_results()
    expected = ValueError if failure == "schema" else cf.StreamingRuntimeError

    async def run():
        before = asyncio.all_tasks()
        with pytest.raises(expected) as caught:
            async with results:
                pytest.fail("invalid materialized input entered the stream")
        if failure == "schema":
            assert str(caught.value) == (
                "stream.inputs.events.schema: expected declared Arrow schema"
            )
        else:
            assert caught.value.category == "validation"
        await results.aclose()
        await results.aclose()
        assert asyncio.all_tasks() == before

    asyncio.run(run())
    gc.collect()
    assert reference() is None


def test_complete_ticks_limits_bytes_and_skips_empty_records() -> None:
    data = pa.table({"ts": pa.array([-3, -3, 0, 1, 1], type=pa.timestamp("us", "UTC"))})
    expr = cf.table_input("q", schema=data.schema, event_time="ts")
    parts = [data.slice(0, 1), data.slice(1, 0), data.slice(1)]
    binding = cf.SourceBinding.from_complete_ticks(
        pa.concat_tables(parts), event_time="ts", budget=cf.EdgeBudget(20, 16)
    )

    async def read(value):
        async with expr.stream(value) as stream:
            return [batch async for batch in stream]

    batches = asyncio.run(read(binding))
    assert [batch.num_rows for batch in batches] == [2, 1, 2]
    assert pa.concat_tables(batches).equals(data)
    with pytest.raises(ValueError, match="budget"):
        cf.SourceBinding.from_complete_ticks(
            data, event_time="ts", budget=cf.EdgeBudget(20, 15)
        )
    empty = cf.SourceBinding.from_complete_ticks(data.slice(0, 0), event_time="ts")
    assert asyncio.run(read(empty)) == []


@pytest.mark.parametrize(
    ("column", "field", "message"),
    [
        (pa.array([0, None], type=pa.timestamp("us")), "ts", "non-null"),
        (pa.array([0, 1], type=pa.timestamp("ns")), "ts", "microsecond"),
        (pa.array([0, 1]), "missing", "missing column"),
        (pa.array([0, 1]), "ts", "microsecond"),
        (pa.array([0, 1]), "", "expected column name"),
    ],
)
def test_complete_ticks_validate_event_time_before_start(column, field, message):
    with pytest.raises(ValueError, match=message):
        cf.SourceBinding.from_complete_ticks(pa.table({"ts": column}), event_time=field)


def test_single_worker_stream_driver_is_shared_only_by_opted_in_plans(monkeypatch):
    import threading

    calls = []
    original = cf.SourceBinding._native_next

    def observe_worker(binding):
        # Coroutine construction runs on the driver. Awaiting it runs on Python.
        calls.append(threading.get_ident())
        return original(binding)

    monkeypatch.setattr(cf.SourceBinding, "_native_next", observe_worker)
    data = pa.table({"value": [1]})
    expr = cf.table_input("events", schema=data.schema)

    async def feed():
        yield data

    async def run(runtime):
        calls.clear()
        async with expr.stream(feed(), runtime=runtime) as stream:
            assert [batch async for batch in stream] == [data]
        return set(calls)

    async def check():
        worker = await run(cf.Runtime.single_worker())
        assert len(worker) == 1
        assert worker == await run(cf.Runtime.single_worker())
        assert worker.isdisjoint(await run(cf.Runtime()))

    asyncio.run(check())
