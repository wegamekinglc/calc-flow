"""Measure settled cumulative SQL snapshots after an untimed grouped bootstrap."""

from __future__ import annotations

import asyncio
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa

import calc_flow as cf

FIXED_QUERY = (
    "SELECT key, SUM(value) AS total, AVG(value) AS mean, "
    "MIN(value) AS lo, MAX(value) AS hi FROM input GROUP BY key"
)
VARIABLE_QUERY = (
    "SELECT key, SUM(value) AS total, AVG(value) AS mean, "
    "MIN(value) AS lo, MAX(value) AS hi, MIN(label) AS label_min "
    "FROM input GROUP BY key"
)


class SqlSnapshotChargeCase:
    """Verify every full Arrow snapshot following fixed-size update batches."""

    def __init__(self, case: dict, _root: Path) -> None:
        groups, touched, updates = (
            case[key] for key in ("groups", "touched", "updates")
        )
        variable = case["scenario"] == "variable"
        ids = np.arange(groups, dtype=np.int64)
        keys = pa.array([f"k{index:05d}" for index in ids], mask=ids == 0)
        values, missing = ids % 31 - 15, ids % 17 == 0
        numeric = pa.array(values, mask=missing)
        inputs = {"key": keys, "value": numeric}
        update = {name: column.slice(0, touched) for name, column in inputs.items()}
        if variable:
            inputs["label"] = pa.repeat("z", groups)
            update["label"] = pa.repeat("a", touched)
        self.bootstrap, self.update = pa.table(inputs), pa.table(update)
        source = cf.table_input("events", schema=self.bootstrap.schema)
        self.query = source.sql(VARIABLE_QUERY if variable else FIXED_QUERY)
        self.config = cf.StreamRuntimeConfig(
            checkpointing=False,
            sql_compact_state_budget=cf.StateBudget(groups, 512 << 20),
        )
        self.expected = tuple(
            self._snapshot(inputs, keys, values, missing, touched, epoch)
            for epoch in range(updates + 1)
        )
        self.loop = asyncio.new_event_loop()

    @staticmethod
    def _snapshot(inputs, keys, values, missing, touched, epoch) -> pa.Table:
        totals = values.copy()
        totals[:touched] *= epoch + 1
        output = {
            "key": keys,
            "total": pa.array(totals, mask=missing),
            "mean": pa.array(values.astype(np.float64), mask=missing),
            "lo": inputs["value"],
            "hi": inputs["value"],
        }
        if "label" in inputs:
            output["label_min"] = (
                pa.chunked_array(
                    [pa.repeat("a", touched), inputs["label"].slice(touched)]
                )
                if epoch
                else inputs["label"]
            )
        return pa.table(output)

    async def _observe(self) -> tuple[float, list[pa.Table]]:
        queue: asyncio.Queue[pa.Table | None] = asyncio.Queue()

        async def source():
            while (batch := await queue.get()) is not None:
                yield batch

        async with self.query.stream(source(), config=self.config) as stream:
            queue.put_nowait(self.bootstrap)
            outputs = [await stream.__anext__()]
            started = perf_counter()
            for _ in self.expected[1:]:
                queue.put_nowait(self.update)
                outputs.append(await stream.__anext__())
            elapsed = perf_counter() - started
            queue.put_nowait(None)
            async for _ in stream:
                raise ValueError("SQL delivered an unexpected additional snapshot")
        return elapsed, outputs

    def sample(self) -> dict:
        seconds, outputs = self.loop.run_until_complete(
            asyncio.wait_for(self._observe(), timeout=60)
        )
        for epoch, (actual, expected) in enumerate(
            zip(outputs, self.expected, strict=True)
        ):
            if not actual.equals(expected, check_metadata=True):
                raise ValueError(
                    f"SQL snapshot {epoch} differs from its full Arrow oracle"
                )
        return {
            "seconds": seconds,
            "correctness": {
                "passed": True,
                "rows": sum(table.num_rows for table in outputs[1:]),
            },
        }

    def finish(self) -> dict:
        return {"state": "completed"}

    def close(self) -> None:
        self.loop.close()
