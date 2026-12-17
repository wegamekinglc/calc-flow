"""Check all twelve outputs of one shared cross-section node without timing."""

from __future__ import annotations

import asyncio
from math import nan

import numpy as np
import pyarrow as pa

from calc_flow import Program, cs, event_time_bucket, exact_time, table_input

ROWS = 3072
VALUES = (1.0, 2.0, 2.0, 4.0, 5.0, None, nan, 10.0)
# Before adding the group offset the mean is 4 and population deviation is 3.
# The five regression pairs lie on a line with slope 1 and the group offset.
EXPECTED = {
    "mean": (4.0,) * 8,
    "demean": (-3.0, -2.0, -2.0, 0.0, 1.0, None, nan, 6.0),
    "zscore": (-1.0, -2 / 3, -2 / 3, 0.0, 1 / 3, None, nan, 2.0),
    "mean_fill": (1.0, 2.0, 2.0, 4.0, 5.0, 4.0, nan, 10.0),
    "residual": (0.0, 0.0, 0.0, 0.0, 0.0, None, None, None),
    "rank": (1.0, 2.5, 2.5, 4.0, 5.0, None, nan, 6.0),
    "percentile": (0.0, 0.3, 0.3, 0.6, 0.8, None, nan, 1.0),
    "top": (False, True, False, True, True, None, None, True),
    "bottom": (True, True, True, False, False, None, None, False),
    "top_quantile": (False, False, False, False, True, None, None, True),
    "bottom_quantile": (True, False, False, False, False, None, None, False),
    "winsorize": (2.0, 2.0, 2.0, 4.0, 4.75, None, nan, 4.75),
}


def fixture(shape: str) -> tuple[pa.Table, list[int]]:
    width = 16 if shape == "partition" else 8
    order = list(range(ROWS))
    if shape == "reorder":
        order = [i ^ 1 if i % 8 < 2 else i for i in order]
    slot = [(i % width) // (width // 8) for i in order]

    # Sector a (odd input rows) precedes sector b in the canonical output.
    def shifted(row: int, value: float | None) -> float | None:
        group = 2 * (row // 16) + (1 - row % 2) if shape == "partition" else row // 8
        return None if value is None else value + group

    time_width = 4 if shape == "bucket" else width
    table = pa.table(
        {
            "stamp": pa.array(
                [i // time_width - 2 for i in order], type=pa.timestamp("us", "UTC")
            ),
            "symbol": [f"S{i % width:02d}" for i in order],
            "seq": pa.array(order, type=pa.uint64()),
            "sector": ["b" if i % 2 == 0 else "a" for i in order],
            "x": [shifted(row, VALUES[slot[j]]) for j, row in enumerate(order)],
            "y": [VALUES[i] if i < 5 else None for i in slot],
        },
        schema=pa.schema(
            [
                pa.field("stamp", pa.timestamp("us", "UTC"), nullable=False),
                pa.field("symbol", pa.string(), nullable=False),
                pa.field("seq", pa.uint64(), nullable=False),
                pa.field("sector", pa.string(), nullable=False),
                pa.field("x", pa.float64()),
                pa.field("y", pa.float64()),
            ]
        ),
    )
    expected = (
        sorted(order, key=lambda i: (i // 16, -int(i % 2), i))
        if shape == "partition"
        else sorted(order)
    )
    return table, expected


def declaration(table: pa.Table, shape: str) -> Program:
    source = table_input(
        "quotes",
        schema=table.schema,
        event_time="stamp",
        entity_by=("symbol",),
        sequence_by=("seq",),
    )
    partitions = (source["sector"],) if shape == "partition" else ()
    group = (
        event_time_bucket(source["stamp"], width_micros=2)
        if shape == "bucket"
        else exact_time(source["stamp"], partition_by=partitions)
    )
    x = source["x"]
    result = source.select(
        "seq",
        mean=cs.mean(x, group=group),
        demean=cs.demean(x, group=group),
        zscore=cs.zscore(x, group=group),
        mean_fill=cs.mean_fill(x, group=group),
        residual=cs.residual(x, source["y"], group=group),
        rank=cs.rank(x, group=group),
        percentile=cs.percentile(x, group=group),
        top=cs.top(x, group=group, count=4, include_ties=False),
        bottom=cs.bottom(x, group=group, count=2),
        top_quantile=cs.top_quantile(x, group=group, fraction=0.4),
        bottom_quantile=cs.bottom_quantile(x, group=group, fraction=0.4),
        winsorize=cs.winsorize(x, group=group, lower=0.25, upper=0.75),
    )
    return Program("verify", mode="batch", inputs=(source,), outputs=(("out", result),))


def check_plan(program: Program) -> None:
    nodes = program.to_project().model_dump()["graph"]["nodes"]
    specs = [
        n["operator"]["spec"] for n in nodes if n["operator"]["kind"] == "cross_section"
    ]
    if len(specs) != 1 or sorted(o["kind"] for o in specs[0]["outputs"]) != sorted(
        EXPECTED
    ):
        raise AssertionError("expected one cross-section node with all twelve outputs")


async def streamed(program: Program, table: pa.Table) -> pa.Table:
    async def feed():
        yield table.slice(0, 1027)
        yield table.slice(1027)

    async with program.stream({"quotes": feed()}) as stream:
        return pa.concat_tables([part.table async for part in stream])


def validate(result: pa.Table, order: list[int]) -> None:
    if result.column_names != ["seq", *EXPECTED] or result["seq"].type != pa.uint64():
        raise AssertionError("unexpected column layout or sequence type")
    np.testing.assert_array_equal(result["seq"].to_numpy(), order)
    for name, group in EXPECTED.items():
        if name in {"mean", "mean_fill", "winsorize"}:
            expected = pa.array(
                [
                    None if value is None else value + offset
                    for offset in range(ROWS // 8)
                    for value in group
                ]
            )
        else:
            expected = pa.array(group * (ROWS // 8))
        actual = result[name]
        if actual.type != expected.type or not actual.is_null().combine_chunks().equals(
            expected.is_null()
        ):
            raise AssertionError(f"{name} type or null mask differs")
        valid = actual.drop_null().to_numpy()
        wanted = expected.drop_null().to_numpy(zero_copy_only=False)
        if pa.types.is_boolean(expected.type):
            np.testing.assert_array_equal(valid, wanted)
        else:
            np.testing.assert_allclose(
                valid, wanted, rtol=0, atol=1e-12, equal_nan=True
            )


if __name__ == "__main__":
    for shape in ("canonical", "reorder", "partition", "bucket"):
        table, order = fixture(shape)
        program = declaration(table, shape)
        stream = program.for_mode("stream")
        check_plan(program)
        check_plan(stream)
        validate(program.collect({"quotes": table})["out"], order)
        validate(asyncio.run(streamed(stream, table)), order)
        print(shape, ROWS, "batch and stream passed")
