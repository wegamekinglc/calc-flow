"""Measure bounded native DISTINCT over many small Arrow input messages."""

from __future__ import annotations

import asyncio
from pathlib import Path
from time import perf_counter

import pyarrow as pa

import calc_flow as cf


class DistinctHistoryCase:
    """Run the public finite-source stream and verify its complete final relation."""

    def __init__(self, case: dict, _root: Path) -> None:
        rows = case["rows"]
        distinct_from = case.get("distinct_from", rows)
        values = [
            None if row % 17 == 0 else (row if row >= distinct_from else row % 64)
            for row in range(rows)
        ]
        table = pa.table({"key": pa.array(values, type=pa.int64())})
        schema = pa.schema([pa.field("key", pa.int64())])
        source = cf.table_input("events", schema=schema)
        self.output = source.distinct(
            ["key"],
            spec=cf.DistinctSpec.bounded_source(cf.StateBudget(rows, 512 << 20)),
        )
        self.binding = cf.SourceBinding.from_arrow(
            table,
            budget=cf.EdgeBudget(
                max_rows=case["source_batch_rows"],
                max_bytes=max(4096, 16 * case["source_batch_rows"]),
            ),
        )
        self.config = cf.StreamRuntimeConfig(checkpointing=False)
        self.schema = schema
        self.expected = set(values)
        self.loop = asyncio.new_event_loop()

    async def _stream(self) -> list[pa.Table]:
        async with self.output.stream(self.binding, config=self.config) as stream:
            return [table async for table in stream]

    def sample(self) -> dict:
        started = perf_counter()
        outputs = self.loop.run_until_complete(self._stream())
        seconds = perf_counter() - started
        if len(outputs) != 1 or not outputs[0].schema.equals(
            self.schema, check_metadata=True
        ):
            raise ValueError(
                "DISTINCT must emit its final relation once with the exact schema"
            )
        values = outputs[0].column(0).to_pylist()
        if set(values) != self.expected or len(values) != len(self.expected):
            raise ValueError("final DISTINCT rows differ from the unique input values")
        return {
            "seconds": seconds,
            "correctness": {"passed": True, "rows": len(values)},
        }

    def finish(self) -> dict:
        return {"state": "completed"}

    def close(self) -> None:
        self.loop.close()
