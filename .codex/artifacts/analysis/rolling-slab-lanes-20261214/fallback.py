"""Check a hot key against an independent rolling oracle and a multi-window control."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from collections import defaultdict, deque
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
from measure import fingerprint

from benchmarks import engine_stream as es
from benchmarks.engine_comparison import workload


async def check(root, scenario):
    data = workload(262_144)
    table = data.table
    if scenario == "sma20":
        # 63 keys in every other cycle become the same key. Within each
        # timestamp, keep the hot key first and retain sequence order.
        symbols = [
            "S000" if (i // 64) % 2 == 0 and i % 64 < 63 else key
            for i, key in enumerate(table["symbol"].to_pylist())
        ]
        table = table.set_column(
            table.column_names.index("symbol"),
            table.schema.field("symbol"),
            pa.array(symbols),
        )
    plan = es.stream_plan(scenario, table, data.dimension)
    ready = es._measure_ready_clock
    counts = []

    async def capture(bindings, **kwargs):
        result = await ready(bindings, **kwargs)
        metrics = next(iter(bindings.job.status()["rolling_metrics"].values()))[
            "watermark"
        ]
        counts.append(metrics["numeric_lanes_started"])
        return result

    with patch.object(es, "_measure_ready_clock", capture):
        result, *_ = await es.run_stream(
            plan,
            {"input": es.stream_events(table, data.entities)},
            root,
            table.num_rows,
            static_join=False,
        )
    if not result.select(table.column_names).equals(table):
        raise AssertionError("payload changed")
    if scenario == "sma20" and counts != [0]:
        raise AssertionError(counts)
    histories = defaultdict(lambda: deque(maxlen=20))
    for key, value, actual in zip(
        table["symbol"].to_pylist(),
        table["price"].to_pylist(),
        result["value"].to_pylist(),
        strict=True,
    ):
        history = histories[key]
        history.append(value)
        expected = None
        if len(history) == 20:
            expected = sum(history) / 20
            if scenario == "dual_sma":
                expected = sum(list(history)[-5:]) / 5 - expected
        if expected != actual:
            raise AssertionError((key, actual, expected))
    return dict(
        scenario=scenario,
        rows=result.num_rows,
        digest=fingerprint(result),
        lanes=counts,
    )


with tempfile.TemporaryDirectory(dir=os.environ["ROLLING_OUT"]) as path:
    print(
        json.dumps(
            [
                asyncio.run(check(Path(path) / name, name))
                for name in ("sma20", "dual_sma")
            ]
        )
    )
