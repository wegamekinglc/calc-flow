"""Check bounded sorting and top-k through the public batch and stream engines."""

from __future__ import annotations

import asyncio
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import calc_flow as cf

SCHEMA = pa.schema(
    [pa.field("score", pa.int64()), pa.field("sequence", pa.uint64(), nullable=False)]
)


def _fixture(
    rows: int, offset: int, fetch: int | None, *, reverse: bool, swap_last: bool
) -> tuple[pa.Table, pa.Table]:
    sequence = np.arange(rows, dtype=np.uint64)
    score = (
        pa.array((sequence // 64).astype(np.int64))
        if reverse
        else pa.array(
            ((sequence * 65_537) % 131_071).astype(np.int64), mask=sequence % 41 == 0
        )
    )
    order = sequence[::-1] if reverse else sequence
    if swap_last:
        order = sequence.copy()
        order[-2:] = sequence[-2:][::-1]
    table = pa.Table.from_arrays((score, pa.array(order)), schema=SCHEMA)
    indices = pc.sort_indices(
        table,
        sort_keys=[("score", "descending"), ("sequence", "ascending")],
        null_placement="at_end",
    )
    return table, table.take(indices.slice(offset, fetch))


class OrderTopKCase:
    """Materialize and check the complete final relation and its exact order."""

    def __init__(self, case: dict, _root: Path) -> None:
        rows, offset, fetch = case["rows"], case["offset"], case["fetch"]
        self.table, self.expected = _fixture(
            rows,
            offset,
            fetch,
            reverse=case.get("reverse", False),
            swap_last=case.get("swap_last", False),
        )
        self.stream = case["backend"].startswith("calc-flow-stream")
        source = cf.table_input("events", schema=SCHEMA)
        sequence_by = ("sequence",) if case.get("sequence_by") else ()
        spec = cf.SortSpec.bounded_source(
            cf.StateBudget(rows, 256 << 20), offset=offset, sequence_by=sequence_by
        )
        score_key = cf.SortKey("score", descending=True, nulls="last")
        keys = (score_key,) if sequence_by else (score_key, cf.SortKey("sequence"))
        self.output = (
            source.sort(keys, spec=spec)
            if fetch is None
            else source.top_k(fetch, keys, spec=spec)
        )
        self.program = cf.Program("bounded-order", mode="batch")
        self.program = self.program.with_input(source).output("output", self.output)
        self.binding = cf.SourceBinding.from_arrow(
            self.table,
            budget=cf.EdgeBudget(
                max_rows=case.get("source_batch_rows", 131_072), max_bytes=16 << 20
            ),
        )
        self.config = cf.StreamRuntimeConfig(checkpointing=False)
        self.loop = asyncio.new_event_loop()

    async def _stream(self) -> pa.Table:
        async with self.output.stream(self.binding, config=self.config) as stream:
            outputs = [output async for output in stream]
        if len(outputs) != 1:
            raise ValueError("bounded order must emit exactly one relation")
        return outputs[0]

    def sample(self) -> dict:
        started = perf_counter()
        result = (
            self.loop.run_until_complete(self._stream())
            if self.stream
            else self.program.collect({"events": self.table})["output"]
        )
        seconds = perf_counter() - started
        if not result.equals(self.expected, check_metadata=True):
            raise ValueError("bounded order output differs from the exact Arrow oracle")
        return {
            "seconds": seconds,
            "correctness": {"passed": True, "rows": result.num_rows},
        }

    def finish(self) -> dict:
        return {"state": "completed"}

    def close(self) -> None:
        self.loop.close()
