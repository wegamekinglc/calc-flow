"""Compare group order, nulls, numeric bits and output boundaries to main."""

from __future__ import annotations

import asyncio
import hashlib
import math
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

import calc_flow._native as native
from calc_flow import Program, cs, exact_time, table_input


def inputs(shape):
    blocks = 512
    rows = blocks * 8
    ids = list(range(rows))
    symbols = ["a", "bb", "c", "d", "e", "f", "z", "é"]
    slots = (
        [1, 0, 2, 3, 4, 5, 6, 7]
        if shape in ("swap", "vary", "dupkey")
        else list(range(8))
    )

    def symbol(i):
        if shape == "vary" and i // 8 in (23, 41):
            return symbols[7 - i % 8]
        if shape == "vary" and i // 8 == 42 and i % 8 == 4:
            return None
        if shape == "dupkey" and i % 8 == 3:
            return "a"
        if shape == "tail" and i == rows - 9:
            return "ê"
        return symbols[slots[i % 8]]

    samples = (
        (0.0, -0.0, -2.0, 2.0, 2.0, None, math.nan, 4.0),
        (math.inf, 1.0, -math.inf, math.inf, math.nan, 0.0, None, 1.0),
        (None, None, None, None, math.nan, None, None, None),
        (5.0, None, None, None, None, None, None, None),
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        (1e308, -1e308, 1e-305, 8e-306, -1e-302, 1e-310, 1e-308, 0.0),
        (4.0, -1.0, 9.0, 9.0, 2.0, 0.0, -0.0, 3.0),
    )
    x = [samples[(i // 8) % len(samples)][i % 8] for i in ids]
    y = [None if i % 9 == 3 else (i % 11) * 1e-212 for i in ids]
    schema = pa.schema(
        [
            pa.field("t", pa.timestamp("us", "UTC"), nullable=False),
            pa.field("s", pa.string()),
            pa.field("seq", pa.uint64(), nullable=False),
            pa.field("x", pa.float64()),
            pa.field("y", pa.float64()),
            pa.field("sector", pa.string()),
            pa.field("u", pa.uint64()),
        ]
    )
    return pa.table(
        dict(
            t=[i // 8 for i in ids],
            s=[symbol(i) for i in ids],
            seq=[(1 << 54) + i for i in ids],
            x=x,
            y=y,
            sector=[("b", "a", None)[i % 3] for i in ids],
            u=[None if i % 9 == 1 else (1 << 54) + i for i in ids],
        ),
        schema=schema,
    )


def declare(table, shape):
    t = table_input(
        "quotes",
        schema=table.schema,
        event_time="t",
        entity_by=("s",),
        sequence_by=("seq",),
    )
    g = exact_time(t["t"], partition_by=(t["sector"],) if shape == "partition" else ())
    x = t["x"]
    result = t.select(
        "seq",
        ranked=cs.rank(
            x, group=g, tie_method="max", null_placement="last", direction="descending"
        ),
        pct=cs.percentile(
            x, group=g, tie_method="min", null_placement="first", min_samples=2
        ),
        thresh=cs.rank(x, group=g, min_samples=6),
        mean=cs.mean(x, group=g, min_samples=2),
        demean=cs.demean(x, group=g, min_samples=2),
        zs=cs.zscore(x, group=g, ddof=1),
        fill=cs.mean_fill(x, group=g, min_samples=2),
        win=cs.winsorize(x, group=g, lower=0.1, upper=0.9, min_samples=2),
        top=cs.top(x, group=g, count=2, include_ties=False),
        bottom=cs.bottom(x, group=g, count=2),
        up=cs.top_quantile(x, group=g, fraction=0.5),
        down=cs.bottom_quantile(x, group=g, fraction=0.25),
        res=cs.residual(x, t["y"], group=g),
        res2=cs.residual(x, t["u" if shape == "mixed" else "x"], group=g),
    )
    return Program("diff", mode="batch", inputs=(t,), outputs=(("result", result),))


def digest(table):
    result = []
    for col in table.columns:
        a = col.combine_chunks()
        b = pc.fill_null(a, False if pa.types.is_boolean(a.type) else 0)
        h = hashlib.sha256(str(b.type).encode())
        h.update(a.is_valid().to_numpy(zero_copy_only=False).tobytes())
        h.update(b.to_numpy(zero_copy_only=False).tobytes())
        result.append(h.hexdigest())
    return result


async def stream(program, table):
    async def feed():
        yield table.slice(0, 2048)
        yield table.slice(2048, 1031)
        yield table.slice(3079)

    async with program.for_mode("stream").stream({"quotes": feed()}) as events:
        outputs = [e.table async for e in events]
    return pa.concat_tables(outputs), [o.num_rows for o in outputs]


if (
    Path(native.__file__).resolve()
    != Path(sys.argv[1]).resolve() / "calc_flow/_native.so"
):
    raise RuntimeError("wrong library")
for shape in ("ordered", "swap", "vary", "dupkey", "tail", "partition", "mixed"):
    table = inputs(shape)
    program = declare(table, shape)
    batch = program.collect({"quotes": table})["result"]
    output, sizes = asyncio.run(stream(program, table))
    if digest(batch) != digest(output) or batch.schema != output.schema:
        raise RuntimeError(shape)
    print(shape, sizes, *digest(output))
