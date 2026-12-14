"""End-to-end examples for the principal native streaming operator families.

The measured scope starts with a declared Program and prepared immutable Arrow
batches. It includes compilation, a fresh native job, source delivery,
watermarks, output conversion, and completion. The scheduled Python shard
collects every case at overhead, small, and standard scales.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

import numpy as np
import pyarrow as pa
import pytest

from benchmarks.report_operator_oracles import _cross_section, _ema
from benchmarks.rolling_indicator_comparison import expected_rolling_mean
from benchmarks.support import (
    BenchmarkFixture,
    benchmark_group,
    record_comparable_identity,
    selected_scale,
)
from benchmarks.warm_stream import BASE, SCHEMA, _segment
from calc_flow import AsofStateLimits, JoinStateLimits, JoinTimeBounds
from calc_flow.symbolic import (
    Field,
    Program,
    cs,
    exact_time,
    rows,
    table,
    table_input,
    ts,
    window,
)

ENTITIES = 16
BATCH_ROWS = 640
WINDOW_TICKS = 10
MAX_ROWS = 20_000
JOIN_MAX_ROWS = 3_200
ASOF_MAX_ROWS = 1_920
SCENARIOS = (
    "expression",
    "sql",
    "rolling_state",
    "rolling_scan_64",
    "rolling_scan_256",
    "cross_section",
    "window_aggregate",
    "stream_join",
    "stream_asof_join",
)


def _source(name: str):
    return table_input(
        name,
        schema=(
            Field("event_time", "timestamp[us, UTC]", nullable=False),
            Field("sequence", "uint64", nullable=False),
            Field("symbol", "string", nullable=False),
            Field("price", "float64", nullable=False),
        ),
        entity_by=("symbol",),
        event_time="event_time",
        sequence_by=("sequence",),
    )


def _scan_output(source, size: int):
    price = source["price"]
    frame = rows(size)
    return source.select(
        "sequence",
        argmax=ts.argmax(price, window=frame),
        argmin=ts.argmin(price, window=frame),
        rank=ts.rank(price, window=frame),
        quantile=ts.quantile(price, window=frame),
        unique_count=ts.unique_count(price, window=frame),
        decay=ts.decay(price, window=frame),
    )


def _joined_output(scenario: str, source, reference, input_rows: int):
    if scenario == "stream_join":
        joined = table.stream_join(
            source,
            reference,
            left_keys=("symbol",),
            right_keys=("symbol",),
            left_event_time="event_time",
            right_event_time="event_time",
            bounds=JoinTimeBounds(timedelta(), timedelta()),
            limits=JoinStateLimits(2 * input_rows, 64 << 20, 2 * input_rows),
        )
    else:
        joined = table.asof_join(
            source,
            reference,
            tolerance=timedelta(),
            limits=AsofStateLimits(4 * input_rows, 256 << 20),
        )
    return joined.select("left__sequence", "right__price")


def _program(scenario: str, input_rows: int) -> Program:
    source = _source("quotes")
    price = source["price"]
    inputs = (source,)
    if scenario == "expression":
        output = source.select("sequence", value=price * 2.0 + 1.0)
    elif scenario == "sql":
        output = source.sql("SELECT sequence, price * 2 + 1 AS value FROM input")
    elif scenario == "rolling_state":
        output = source.select(
            "sequence",
            mean=ts.mean(price, window=rows(20)),
            average=ts.average(price),
            ewma=ts.ewma(price, span=20),
        )
    elif scenario.startswith("rolling_scan_"):
        output = _scan_output(source, int(scenario.rsplit("_", 1)[1]))
    elif scenario == "cross_section":
        group = exact_time(source["event_time"])
        output = source.select(
            "sequence",
            mean=cs.mean(price, group=group),
            residual=cs.residual(price, source["sequence"], group=group),
            top=cs.top_quantile(price, group=group, fraction=0.25),
            bottom=cs.bottom_quantile(price, group=group, fraction=0.25),
        )
    elif scenario == "window_aggregate":
        output = window.tumbling(
            source,
            event_time="event_time",
            size_micros=WINDOW_TICKS * 1_000_000,
            group_by=("symbol",),
            aggregates=(window.sum("price", output="value"),),
        )
    elif scenario in ("stream_join", "stream_asof_join"):
        reference = _source("reference")
        inputs = (source, reference)
        output = _joined_output(scenario, source, reference, input_rows)
    else:
        raise ValueError(f"unsupported stream operator benchmark: {scenario}")
    return Program(
        f"benchmark-{scenario}",
        engine="streaming",
        inputs=inputs,
        outputs=(("result", output),),
    )


def _workload(scenario: str) -> tuple[pa.Table, tuple[pa.Table, ...]]:
    scale = selected_scale()
    size = ENTITIES * WINDOW_TICKS
    cap = {
        "stream_join": JOIN_MAX_ROWS,
        "stream_asof_join": ASOF_MAX_ROWS,
    }.get(scenario, MAX_ROWS)
    input_rows = min(scale.table_rows, cap) // size * size
    source = _segment(0, input_rows, ENTITIES)
    assert source.schema.equals(SCHEMA)
    parts = tuple(
        pa.Table.from_batches([batch])
        for batch in source.to_batches(max_chunksize=BATCH_ROWS)
    )
    return source, parts


async def _feed(parts: tuple[pa.Table, ...]):
    for part in parts:
        yield part


async def _run(program: Program, parts: tuple[pa.Table, ...], joined: bool) -> pa.Table:
    inputs = {"quotes": _feed(parts)}
    if joined:
        inputs["reference"] = _feed(parts)
    outputs = []
    async with program.stream(inputs) as results:
        async for event in results:
            if event.name != "result":
                raise RuntimeError(f"unexpected stream output: {event.name}")
            outputs.append(event.table)
    return pa.concat_tables(outputs)


RTOL = 1e-10
ATOL = 1e-10

_ROLLING_SCAN_SCHEMA = (
    ("sequence", pa.uint64(), False),
    ("argmax", pa.uint64(), True),
    ("argmin", pa.uint64(), True),
    ("rank", pa.uint64(), True),
    ("quantile", pa.float64(), True),
    ("unique_count", pa.uint64(), True),
    ("decay", pa.float64(), True),
)
EXPECTED_SCHEMAS = {
    "expression": (
        ("sequence", pa.uint64(), False),
        ("value", pa.float64(), False),
    ),
    "sql": (
        ("sequence", pa.uint64(), False),
        ("value", pa.float64(), False),
    ),
    "rolling_state": (
        ("sequence", pa.uint64(), False),
        ("mean", pa.float64(), True),
        ("average", pa.float64(), True),
        ("ewma", pa.float64(), True),
    ),
    "rolling_scan_64": _ROLLING_SCAN_SCHEMA,
    "rolling_scan_256": _ROLLING_SCAN_SCHEMA,
    "cross_section": (
        ("sequence", pa.uint64(), False),
        ("mean", pa.float64(), True),
        ("residual", pa.float64(), True),
        ("top", pa.bool_(), True),
        ("bottom", pa.bool_(), True),
    ),
    "window_aggregate": (
        ("window_start", pa.timestamp("us", tz="UTC"), False),
        ("window_end", pa.timestamp("us", tz="UTC"), False),
        ("symbol", pa.string(), False),
        ("value", pa.float64(), True),
    ),
    "stream_join": (
        ("left__sequence", pa.uint64(), False),
        ("right__price", pa.float64(), False),
    ),
    "stream_asof_join": (
        ("left__sequence", pa.uint64(), False),
        ("right__price", pa.float64(), True),
    ),
}


def _assert_schema(scenario: str, output: pa.Table) -> None:
    actual = [(field.name, field.type, field.nullable) for field in output.schema]
    assert actual == list(EXPECTED_SCHEMAS[scenario]), (
        f"{scenario} output schema changed: {actual}"
    )


def _assert_column(
    output: pa.Table,
    name: str,
    expected: np.ndarray,
    *,
    nulls: np.ndarray | None = None,
) -> None:
    column = output[name]
    expected_values = np.asarray(expected)
    expected_nulls = (
        np.zeros(output.num_rows, dtype=bool)
        if nulls is None
        else np.asarray(nulls, dtype=bool)
    )
    assert expected_values.shape == (output.num_rows,), (
        f"{name} expected shape {expected_values.shape}, got {output.num_rows}"
    )
    assert expected_nulls.shape == (output.num_rows,)
    actual_nulls = np.asarray(column.is_null().to_pylist(), dtype=bool)
    np.testing.assert_array_equal(actual_nulls, expected_nulls)
    actual = column.to_numpy(zero_copy_only=False)[~expected_nulls]
    wanted = expected_values[~expected_nulls]
    if pa.types.is_boolean(column.type):
        np.testing.assert_array_equal(actual, wanted.astype(bool))
    elif pa.types.is_integer(column.type):
        np.testing.assert_array_equal(actual, wanted.astype(actual.dtype))
    elif pa.types.is_floating(column.type):
        np.testing.assert_allclose(
            actual.astype(np.float64),
            wanted.astype(np.float64),
            rtol=RTOL,
            atol=ATOL,
            equal_nan=True,
        )
    else:
        raise AssertionError(f"unexpected benchmark output type {column.type}")


def _rolling_scan_expected(
    prices: np.ndarray, sequence: np.ndarray, window: int
) -> dict[str, np.ndarray]:
    matrix = prices.reshape(-1, ENTITIES)
    rows = len(prices)
    columns = {
        name: np.full(rows, np.nan, dtype=np.float64)
        for name in (
            "argmax",
            "argmin",
            "rank",
            "quantile",
            "unique_count",
            "decay",
        )
    }
    for entity in range(ENTITIES):
        series = matrix[:, entity]
        for end in range(len(series)):
            values = series[max(0, end + 1 - window) : end + 1]
            count = len(values)
            current = values[-1]
            position = end * ENTITIES + entity
            columns["argmax"][position] = count - 1 - int(np.argmax(values))
            columns["argmin"][position] = count - 1 - int(np.argmin(values))
            rank = int(np.sum(values < current))
            columns["rank"][position] = rank
            columns["quantile"][position] = rank / (count - 1) if count > 1 else np.nan
            columns["unique_count"][position] = int(np.unique(values).size)
            weights = np.arange(window - count + 1, window + 1, dtype=np.float64)
            columns["decay"][position] = np.average(values, weights=weights)
    columns["sequence"] = sequence
    return columns


def _window_expected(
    source: pa.Table,
) -> tuple[list[object], list[object], list[str], np.ndarray]:
    sequence = source["sequence"].to_numpy()
    prices = source["price"].to_numpy()
    symbols = source["symbol"].to_pylist()
    groups: dict[tuple[int, str], float] = {}
    for seq, symbol, price in zip(sequence, symbols, prices, strict=True):
        window = int(seq) // ENTITIES // WINDOW_TICKS
        key = (window, str(symbol))
        groups[key] = groups.get(key, 0.0) + float(price)
    ordered = sorted(groups.items())
    starts = [
        BASE + timedelta(seconds=window * WINDOW_TICKS) for (window, _), _ in ordered
    ]
    ends = [
        BASE + timedelta(seconds=(window + 1) * WINDOW_TICKS)
        for (window, _), _ in ordered
    ]
    names = [symbol for (_, symbol), _ in ordered]
    values = np.asarray([value for _, value in ordered], dtype=np.float64)
    return starts, ends, names, values


def _validate(scenario: str, output: pa.Table, source: pa.Table) -> None:
    expected_rows = (
        source.num_rows // WINDOW_TICKS
        if scenario == "window_aggregate"
        else source.num_rows
    )
    assert output.num_rows == expected_rows
    _assert_schema(scenario, output)
    prices = source["price"].to_numpy()
    sequence = source["sequence"].to_numpy()
    if scenario in ("expression", "sql"):
        _assert_column(output, "sequence", sequence)
        _assert_column(output, "value", prices * 2 + 1)
        return
    if scenario == "rolling_state":
        matrix = prices.reshape(-1, ENTITIES)
        average = (
            np.cumsum(matrix, axis=0) / np.arange(1, len(matrix) + 1)[:, None]
        ).reshape(-1)
        _assert_column(output, "sequence", sequence)
        _assert_column(
            output,
            "mean",
            expected_rolling_mean(prices, entities=ENTITIES, window=20),
        )
        _assert_column(output, "average", average)
        _assert_column(output, "ewma", _ema(matrix, 20).reshape(-1))
        return
    if scenario.startswith("rolling_scan_"):
        window = int(scenario.rsplit("_", 1)[1])
        expected = _rolling_scan_expected(prices, sequence, window)
        quantile_nulls = np.asarray(sequence) < ENTITIES
        _assert_column(output, "sequence", sequence)
        for name in (
            "argmax",
            "argmin",
            "rank",
            "quantile",
            "unique_count",
            "decay",
        ):
            _assert_column(
                output,
                name,
                expected[name],
                nulls=quantile_nulls if name == "quantile" else None,
            )
        return
    if scenario == "cross_section":
        data = {
            "x": prices,
            "y": sequence,
            "fill": np.zeros(len(prices), dtype=np.float64),
        }
        _assert_column(output, "sequence", sequence)
        _assert_column(
            output, "mean", _cross_section("cs_mean", data, ENTITIES).reshape(-1)
        )
        _assert_column(
            output,
            "residual",
            _cross_section("cs_residual", data, ENTITIES).reshape(-1),
        )
        _assert_column(
            output,
            "top",
            _cross_section("cs_top_quantile25", data, ENTITIES).reshape(-1),
        )
        _assert_column(
            output,
            "bottom",
            _cross_section("cs_bottom_quantile25", data, ENTITIES).reshape(-1),
        )
        return
    if scenario == "window_aggregate":
        starts, ends, names, values = _window_expected(source)
        assert len(starts) == expected_rows
        assert output["window_start"].to_pylist() == starts
        assert output["window_end"].to_pylist() == ends
        assert output["symbol"].to_pylist() == names
        _assert_column(output, "value", values)
        return
    if scenario in ("stream_join", "stream_asof_join"):
        _assert_column(output, "left__sequence", sequence)
        _assert_column(output, "right__price", prices)
        return
    raise AssertionError(f"unhandled stream benchmark scenario {scenario}")


@pytest.mark.benchmark(
    group=benchmark_group("stream-operators"), min_rounds=3, max_time=1.0
)
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("_scale", [selected_scale().name])
def test_stream_operator_lifecycle(
    benchmark: BenchmarkFixture, scenario: str, _scale: str
) -> None:
    source, parts = _workload(scenario)
    program = _program(scenario, source.num_rows)
    joined = scenario in ("stream_join", "stream_asof_join")

    def run() -> pa.Table:
        return asyncio.run(_run(program, parts, joined))

    _validate(scenario, run(), source)
    benchmark.extra_info = {
        **benchmark.extra_info,
        "scenario": scenario,
        "scope": "program-stream-lifecycle-to-arrow",
        "scale": selected_scale().name,
        "backend": "calc-flow-stream",
        "input_rows": source.num_rows * (2 if joined else 1),
        "output_rows": (
            source.num_rows // WINDOW_TICKS
            if scenario == "window_aggregate"
            else source.num_rows
        ),
        "stream_batch_rows": BATCH_ROWS,
        "stream_entities": ENTITIES,
    }
    record_comparable_identity(
        benchmark,
        workload_identity={
            "scenario": scenario,
            "scope": "program-stream-lifecycle-to-arrow",
            "backend": "calc-flow-stream",
            "scale": selected_scale().name,
            "rows_per_input": source.num_rows,
            "batch_rows": BATCH_ROWS,
            "entities": ENTITIES,
            "window_ticks": WINDOW_TICKS,
            "fixture": "warm_stream._segment",
        },
        dependency_packages=("numpy", "pyarrow", "pytest", "pytest-benchmark"),
    )
    _validate(scenario, benchmark(run), source)
