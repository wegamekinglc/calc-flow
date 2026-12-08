from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest

from calc_flow import (
    Batch,
    Cursor,
    Data,
    ManagedCheckpointRuntime,
    PipelineBuilder,
    ReplayPositioning,
    Runtime,
    SinkBinding,
    SourceBinding,
    SourceBoundedness,
    SourceCapabilities,
    SourceDeliveryCapability,
    StreamingRunner,
    StreamingRuntimeError,
    StreamRuntimeConfig,
)
from calc_flow.symbolic import Field, Program, table_input, window


class _Source:
    def __init__(self, table: pa.Table, events: list[str]) -> None:
        self.table: pa.Table | None = table
        self.schema = table.schema
        self.events = events

    def capabilities(self) -> SourceCapabilities:
        self.events.append("capabilities")
        return SourceCapabilities(
            ReplayPositioning.UNSUPPORTED,
            SourceDeliveryCapability.LOSSLESS,
            max_batch_rows=2,
            max_batch_bytes=1024,
            schema=self.schema,
            boundedness=SourceBoundedness.BOUNDED,
        )

    async def open(self, cursor: Cursor | None) -> None:
        self.events.append("source.open")

    async def next(self) -> Data | None:
        table, self.table = self.table, None
        return (
            None if table is None else Data(Batch.from_pyarrow(table), Cursor(b"1", {}))
        )

    async def close(self) -> None:
        self.events.append("source.close")


class _Sink:
    def __init__(self, events: list[str]) -> None:
        self.tables: list[pa.Table] = []
        self.events = events

    async def open(self) -> None:
        self.events.append("sink.open")

    async def write(self, batch: Batch) -> None:
        self.tables.append(batch.to_pyarrow())

    async def close(self) -> None:
        self.events.append("sink.close")


def test_window_sharding_pilot_rejects_managed_checkpoints(tmp_path: Path) -> None:
    plan = PipelineBuilder("sharding").expression("select", "v = a").compile_stream()
    with pytest.raises(
        ValueError, match="window_key_sharding requires disabled checkpoints"
    ):
        StreamingRunner(
            plan,
            {},
            {},
            ManagedCheckpointRuntime(tmp_path),
            window_key_sharding=True,
        )


def test_window_sharding_pilot_rejects_topology_before_connector_callbacks() -> None:
    plan = PipelineBuilder("unsupported").expression("select", "v = a").compile_stream()
    events: list[str] = []
    (binding,) = plan.source_binding_ids
    (output,) = plan.sink_binding_ids
    runner = StreamingRunner(
        plan,
        {binding: SourceBinding(_Source(pa.table({"a": [1]}), events))},
        {output: [SinkBinding.ordinary("sink", _Sink(events))]},
        config=StreamRuntimeConfig(checkpointing=False),
        window_key_sharding=True,
    )
    with pytest.raises(StreamingRuntimeError, match="requires exactly one Window"):
        runner.start()
    assert events == []


def _window_plan(*, calculated: bool = False):
    fields = [
        Field("ts", "timestamp[us, UTC]"),
        Field("entity", "string"),
        Field("value", "float64"),
    ]
    source_table = table_input("events", schema=fields, event_time="ts")
    values = (
        source_table.select("ts", "entity", adjusted=source_table["value"] + 1.0)
        if calculated
        else source_table
    )
    totals = window.tumbling(
        values,
        event_time="ts",
        size_micros=10,
        group_by=("entity",),
        aggregates=(window.sum("adjusted" if calculated else "value", output="total"),),
    ).select("entity", "total")
    return Program(
        "pilot",
        engine="streaming",
        inputs=(source_table,),
        outputs=(("totals", totals),),
    ).compile_stream(Runtime())


@pytest.mark.parametrize("calculated", [False, True])
def test_window_sharding_pilot_checks_symbolic_ingress(calculated: bool) -> None:
    plan = _window_plan(calculated=calculated)
    table = pa.table(
        {
            "ts": pa.array([1, 2], type=pa.timestamp("us", "UTC")),
            "entity": ["a", "a"],
            "value": [2.0, 3.0],
        }
    )
    events: list[str] = []
    sink = _Sink(events)
    (binding,) = plan.source_binding_ids
    (output,) = plan.sink_binding_ids
    runner = StreamingRunner(
        plan,
        {binding: SourceBinding(_Source(table, events))},
        {output: [SinkBinding.ordinary("sink", sink)]},
        config=StreamRuntimeConfig(checkpointing=False),
        window_key_sharding=True,
    )
    if calculated:
        with pytest.raises(
            StreamingRuntimeError,
            match="requires one ordinary sink and a linear Window path",
        ):
            runner.start()
        assert events == []
        return
    job = runner.start()
    assert job.wait().state == "completed"
    assert pa.concat_tables(sink.tables).to_pydict() == {
        "entity": ["a"],
        "total": [5.0],
    }
