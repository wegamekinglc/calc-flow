"""Verify cumulative grouped AVG through the public stream interface."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa

import calc_flow as cf


def _batch_and_oracle(case: dict) -> tuple[pa.Table, pa.Table, tuple[pa.Table, ...]]:
    groups, touched = case["groups"], case["touched"]
    history_repeats = case.get("history_repeats", 1)
    update_repeats = case.get("update_repeats", 1)
    arrow_type = pa.type_for_alias(case["scenario"])
    ids = np.arange(groups, dtype=np.int64)
    keys = pa.array(ids, mask=ids == 0)
    value_limit = (1 << (min(arrow_type.bit_width, 32) - 1)) - 1
    opening = np.where(ids % 2 == 0, value_limit, -value_limit + ids % 17)
    changed = np.where(ids[:touched] % 3 == 0, 7, -3)
    missing = ids % 23 == 1
    bootstrap = _input(ids, opening, missing, arrow_type, history_repeats)
    update = _input(
        ids[:touched], changed, missing[:touched], arrow_type, update_repeats
    )
    expected = tuple(
        _snapshot(
            keys,
            opening * history_repeats,
            changed,
            missing,
            (history_repeats, epoch * update_repeats),
        )
        for epoch in range(case["updates"] + 1)
    )
    return bootstrap, update, expected


def _input(ids, values, missing, arrow_type, repeats: int) -> pa.Table:
    ids = np.tile(ids, repeats)
    return pa.table(
        {
            "key": pa.array(ids, mask=ids == 0),
            "value": pa.array(
                np.tile(values, repeats),
                type=arrow_type,
                mask=np.tile(missing, repeats),
            ),
        }
    )


def _snapshot(keys, opening, changed, missing, counts: tuple[int, int]) -> pa.Table:
    history, updates = counts
    touched = len(changed)
    totals = opening.copy()
    totals[:touched] += changed * updates
    averages = totals.astype(np.float64)
    averages[:touched] /= history + updates
    averages[touched:] /= history
    return pa.table({"key": keys, "mean": pa.array(averages, mask=missing)}).sort_by(
        "key"
    )


class GroupedAverageCase:
    """Measure a warm grouped AVG suffix and verify all snapshots."""

    def __init__(self, case: dict, _root: Path) -> None:
        self.bootstrap, self.update, self.expected = _batch_and_oracle(case)
        source = cf.table_input("events", schema=self.bootstrap.schema)
        self.query = source.sql(
            "SELECT key, AVG(value) AS mean FROM input GROUP BY key"
        )
        partitions = case.get("datafusion_partitions", 1)
        self.options = cf.RunOptions(
            datafusion=cf.DataFusionConfig(target_partitions=partitions),
            stream=cf.StreamRuntimeConfig(checkpointing=False),
        )
        self.include_bootstrap = case.get("include_bootstrap", False)
        self.loop = asyncio.new_event_loop()
        self.compact_budget_admission: str | None = None

    async def _probe_compact_admission(self) -> str:
        async def source():
            yield self.bootstrap

        options = replace(
            self.options,
            stream=cf.StreamRuntimeConfig(
                checkpointing=False,
                sql_compact_state_budget=cf.StateBudget(
                    self.expected[0].num_rows, 1 << 20
                ),
            ),
        )
        try:
            async with self.query.stream(source(), options=options) as stream:
                snapshots = [table async for table in stream]
        except cf.StreamingRuntimeError as error:
            # Native startup redacts validation details. This records rejection
            # of the compact-budget probe. The otherwise identical uncapped
            # run must pass the complete Arrow oracle in sample().
            if error.category == "validation":
                return "rejected"
            raise
        except (ValueError, cf.ConfigError) as error:
            message = str(error)
            if (
                "sql_compact_state_budget" in message
                and "requires compact execution" in message
            ):
                return "rejected"
            raise
        [snapshot] = snapshots
        if not snapshot.sort_by("key").equals(self.expected[0], check_metadata=True):
            raise ValueError(
                "compact admission produced an incorrect bootstrap snapshot"
            )
        return "accepted"

    async def _observe(self) -> tuple[float, list[pa.Table]]:
        queue: asyncio.Queue[pa.Table | None] = asyncio.Queue(maxsize=1)

        async def source():
            while (batch := await queue.get()) is not None:
                yield batch

        async with self.query.stream(source(), options=self.options) as stream:
            started = perf_counter() if self.include_bootstrap else None
            queue.put_nowait(self.bootstrap)
            outputs = [await stream.__anext__()]
            if started is None:
                started = perf_counter()
            for _ in self.expected[1:]:
                queue.put_nowait(self.update)
                outputs.append(await stream.__anext__())
            seconds = perf_counter() - started
            queue.put_nowait(None)
            async for _ in stream:
                raise ValueError("grouped AVG emitted an unexpected snapshot")
        return seconds, outputs

    def sample(self) -> dict:
        if self.compact_budget_admission is None:
            self.compact_budget_admission = self.loop.run_until_complete(
                asyncio.wait_for(self._probe_compact_admission(), timeout=60)
            )
        seconds, outputs = self.loop.run_until_complete(
            asyncio.wait_for(self._observe(), timeout=60)
        )
        for epoch, (actual, expected) in enumerate(
            zip(outputs, self.expected, strict=True)
        ):
            if not actual.sort_by("key").equals(expected, check_metadata=True):
                raise ValueError(
                    f"grouped AVG differs from the Arrow oracle at epoch {epoch}"
                )
        timed = outputs if self.include_bootstrap else outputs[1:]
        return {
            "seconds": seconds,
            "compact_budget_admission": self.compact_budget_admission,
            "bootstrap_rows": self.bootstrap.num_rows,
            "rows_per_update": self.update.num_rows,
            "correctness": {
                "passed": True,
                "rows": sum(table.num_rows for table in timed),
            },
        }

    def finish(self) -> dict:
        return {"state": "completed"}

    def close(self) -> None:
        self.loop.close()
