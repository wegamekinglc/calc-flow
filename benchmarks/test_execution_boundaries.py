"""First-call table, prepared array and owned two-output stream timings."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import numpy as np
import psutil
import pyarrow as pa
import pytest

import calc_flow as cf
from benchmarks.support import (
    benchmark_group,
    record_comparable_identity,
    selected_scale,
)
from calc_flow import array

_SAMPLING = {"rounds": 10, "iterations": 1, "warmup_rounds": 1}


def _record(benchmark, scenario: str, scope: str, rows: int, **parameters) -> None:
    descriptor = {
        "scenario": scenario,
        "scope": scope,
        "backend": "calc-flow",
        "scale": selected_scale().name,
        "input_rows": rows,
        "output_rows": rows,
    }
    benchmark.extra_info = {
        **benchmark.extra_info,
        **descriptor,
        "process_rss_bytes": psutil.Process().memory_info().rss,
    }
    record_comparable_identity(
        benchmark,
        workload_identity={
            **descriptor,
            "parameters": parameters,
            "sampling": dict(_SAMPLING),
        },
        dependency_packages=("numpy", "pyarrow", "pytest", "pytest-benchmark"),
    )


@pytest.mark.benchmark(group=benchmark_group("compute-first-call"))
def test_compute_first_call(benchmark) -> None:
    rows = selected_scale().table_rows
    x = np.arange(rows, dtype=np.float64)
    y = x % 17
    data = pa.table({"x": x, "y": y})
    product = x * y
    expected = pa.table(
        {"a": (product + 1) * 2, "b": (product + 1) * 3, "c": product + 5}
    )

    def build(source):
        inner = source["x"] * source["y"]
        middle = inner + 1.0
        return source.select(a=middle * 2.0, b=middle * 3.0, c=inner + 5.0)

    def setup():
        return (data, build), {"runtime": cf.Runtime()}

    def check(result):
        assert result.column_names == expected.column_names
        for name in expected.column_names:
            assert result[name].type == pa.float64()
            assert result[name].equals(expected[name])

    check(cf.compute(data, build, runtime=cf.Runtime()))
    _record(
        benchmark,
        "nested-cse",
        "fresh-runtime-compute-to-arrow",
        rows,
        fixture="float64-index-mod17-v1",
        shared_levels=2,
    )
    check(benchmark.pedantic(cf.compute, setup=setup, **_SAMPLING))


@pytest.mark.benchmark(group=benchmark_group("prepared-array"))
def test_prepared_float32_array(benchmark) -> None:
    rows = selected_scale().array_elements
    values = np.arange(rows, dtype=np.float32) % 97
    expected = values * values + values
    inputs = {"x": array.asarray(pa.array(values))}
    x = cf.array_input("x", dtype="float32", shape=(None,))
    program = cf.Program("prepared", mode="batch", outputs={"z": x * x + x})
    runtime = cf.Runtime()
    array.register_native(runtime)
    plan = program.prepare_arrays(runtime=runtime)

    def check(result):
        assert list(result) == ["z"]
        output = result["z"]
        assert output.shape == expected.shape
        assert output.dtype == "float32"
        actual = output.to_arrow()
        assert actual.null_count == 0
        np.testing.assert_array_equal(actual.to_numpy(), expected)

    check(plan.run(inputs))
    _record(
        benchmark,
        "float32-square-plus-input",
        "prepared-array-run",
        rows,
        fixture="float32-index-mod97-v1",
        expression="x*x+x",
    )
    check(benchmark.pedantic(plan.run, args=(inputs,), **_SAMPLING))


@pytest.mark.benchmark(group=benchmark_group("rolling-late-output"))
def test_rolling_late_output(benchmark) -> None:
    rows = 1_000
    base = datetime(1970, 1, 1, tzinfo=timezone.utc)
    schema = pa.schema(
        [
            pa.field("ts", pa.timestamp("us", tz="UTC"), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("seq", pa.uint64(), nullable=False),
            pa.field("x", pa.float64()),
        ]
    )
    seq = np.arange(rows)
    late = seq % 100 == 0
    values = seq.astype(np.float64)
    data = pa.table(
        {
            "ts": np.where(late, 0, seq + 1),
            "symbol": ["a"] * rows,
            "seq": seq,
            "x": values,
        },
        schema=schema,
    )
    source = cf.table_input(
        "events",
        schema=schema,
        entity_by=["symbol"],
        event_time="ts",
        sequence_by=["seq"],
    )
    pair = cf.with_late_output(
        source.with_columns(avg=cf.ts.mean(source["x"], window=cf.rows(2)))
    )
    program = cf.Program(
        "late", mode="stream", outputs={"normal": pair.output, "late": pair.late}
    )
    start = cf.Watermark(base + timedelta(microseconds=1))
    end = cf.Watermark(base + timedelta(microseconds=rows))

    async def batches():
        yield start
        yield data
        yield end

    async def consume():
        outputs = {"normal": [], "late": []}
        async with program.stream(
            {"events": batches()}, watermarks=cf.SourceProvidedWatermarks()
        ) as results:
            async for event in results:
                outputs[event.name].append(event.table)
        return outputs

    def run():
        return asyncio.run(consume())

    accepted = values[~late]
    means = (accepted + np.concatenate((accepted[:1], accepted[:-1]))) / 2

    def check(outputs):
        normal = pa.concat_tables(outputs["normal"])
        diagnostics = pa.concat_tables(outputs["late"])
        assert (normal.num_rows, diagnostics.num_rows) == (990, 10)
        np.testing.assert_array_equal(normal["seq"].to_numpy(), seq[~late])
        np.testing.assert_array_equal(normal["avg"].to_numpy(), means)
        np.testing.assert_array_equal(diagnostics["seq"].to_numpy(), seq[late])
        np.testing.assert_array_equal(
            diagnostics["_cf_late_row_index"].to_numpy(), seq[late]
        )
        assert diagnostics["_cf_late_reason"].to_pylist() == ["late_row"] * 10
        assert diagnostics["_cf_late_event_time_micros"].to_pylist() == [0] * 10
        assert diagnostics["_cf_late_watermark_micros"].to_pylist() == [1] * 10

    check(run())
    _record(
        benchmark,
        "rolling-mean-late",
        "owned-stream-through-close",
        rows,
        fixture="single-entity-explicit-watermarks-v1",
        window=2,
        late_stride=100,
        normal_rows=990,
        late_rows=10,
    )
    check(benchmark.pedantic(run, **_SAMPLING))
