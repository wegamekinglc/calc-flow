from __future__ import annotations

from collections import UserDict, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pytest

import calc_flow as cf
from calc_flow import array


def _runtime() -> cf.Runtime:
    runtime = cf.Runtime()
    array.register_native(runtime)
    return runtime


def test_fused_scratch_includes_every_concurrent_tile(monkeypatch):
    monkeypatch.setenv("TOKIO_WORKER_THREADS", "2")
    x = cf.array_input("x", dtype="float64", shape=(None,))
    program = cf.Program("tiles", mode="batch", outputs={"z": (x * x) + x})
    runtime = _runtime()
    size = 65_536
    data = {"x": array.asarray(pa.array(np.full(size, 3.0)))}
    peak = size * 8 + np.dtype(np.uintp).itemsize + 2 * 256 * 8

    def run(limit):
        plan = program.prepare_arrays(
            runtime=runtime,
            array_options=array.ArrayExecutionOptions(max_allocation_bytes=limit),
        )
        return plan.run(data)["z"].to_arrow()

    with pytest.raises(cf.ConfigError, match="scratch.bytes"):
        run(peak - 1)
    assert run(peak).equals(pa.array(np.full(size, 12.0)))


def test_prepare_arrays_shares_named_input_and_output_aliases() -> None:
    values = np.frombuffer(np.arange(10.0).tobytes(), dtype=np.float64)[2:]
    source = array.asarray(values, copy=False)
    x = cf.array_input("x", dtype="float64", shape=(None,))
    program = cf.Program("aliases", mode="batch", outputs={"first": x, "again": x})

    plan = program.prepare_arrays(runtime=_runtime())
    result = plan.run({"x": source})
    assert list(result) == ["first", "again"]
    for value in result.values():
        view = value.to_numpy(copy=False)
        assert view.ctypes.data == values.ctypes.data
        assert not view.flags.writeable
        np.testing.assert_array_equal(view, values)


class _ObservedInputs(UserDict[str, array.NativeArray]):
    def __init__(self, owners: dict[str, array.NativeArray]) -> None:
        super().__init__(owners)
        self.lookups: list[str] = []

    def __getitem__(self, name: str) -> array.NativeArray:
        self.lookups.append(name)
        return super().__getitem__(name)


def test_shared_ta_graph_binds_once_and_preserves_eager_ports() -> None:
    names = ("open", "high", "low", "close")
    declarations = tuple(
        cf.array_input(name, dtype="float64", shape=(None,)) for name in names
    )
    _, high, low, close = declarations
    bop = array.ta.bop(*declarations)
    trend = array.ta.supertrend(high, low, close, time_period=2)
    engulfing = array.ta.cdlengulfing(*declarations)
    bounds = array.ta.minmaxindex(close, time_period=3)
    graph = cf.Program(
        "ohlc",
        mode="batch",
        outputs={
            "trend": trend.trend,
            "band": trend.supertrend,
            "engulfing": engulfing,
            "maximum": bounds.max_idx,
            "direction_above": trend.trend > engulfing,
            "range": (bop + high - low) * close,
        },
    )

    source = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0], dtype=np.float64)
    columns = (source - 0.25, source + 1.0, source - 1.0, source)
    owners = tuple(
        array.asarray(np.frombuffer(values.tobytes(), dtype=np.float64))
        for values in columns
    )
    inputs = _ObservedInputs(dict(zip(names, owners)))
    result = graph.prepare_arrays(runtime=_runtime()).run(inputs)
    assert sorted(inputs.lookups) == sorted(names)
    assert list(result) == [
        "trend",
        "band",
        "engulfing",
        "maximum",
        "direction_above",
        "range",
    ]

    _, high_owner, low_owner, close_owner = owners
    eager_trend = array.ta.supertrend(high_owner, low_owner, close_owner, time_period=2)
    eager_bop = array.ta.bop(*owners)
    eager_engulfing = array.ta.cdlengulfing(*owners)
    expected = {
        "trend": eager_trend.trend,
        "band": eager_trend.supertrend,
        "engulfing": eager_engulfing,
        "maximum": array.ta.minmaxindex(close_owner, time_period=3).max_idx,
        "direction_above": array.greater(eager_trend.trend, eager_engulfing),
        "range": array.multiply(
            array.subtract(array.add(eager_bop, high_owner), low_owner), close_owner
        ),
    }
    assert result["trend"].dtype == "int32"
    assert result["band"].dtype == "float64"
    assert result["trend"].to_arrow().buffers()[0].address == (
        result["band"].to_arrow().buffers()[0].address
    )
    for name, value in expected.items():
        assert result[name].to_arrow().equals(value.to_arrow())


def test_graph_can_retry_and_return_int32_arrow_slices() -> None:
    x = cf.array_input("x", dtype="int32", shape=(2,))
    program = cf.Program("int32", mode="batch", outputs={"x_view": x})
    runtime = _runtime()
    plan = program.prepare_arrays(runtime=runtime)
    source = pa.array([1, None, 3], type=pa.int32()).slice(1)
    owner = array.asarray(source)

    with pytest.raises(ValueError, match=r"inputs\.x"):
        plan.run({})
    defaulted = defaultdict(lambda: owner)
    with pytest.raises(ValueError, match=r"inputs\.x"):
        plan.run(defaulted)
    assert not defaulted
    with pytest.raises(ValueError, match="unexpected input"):
        plan.run({"x": owner, "unused": owner})
    with pytest.raises(TypeError, match=r"inputs\.x.*NativeArray"):
        plan.run({"x": source})
    with pytest.raises(cf.ConfigError, match=r"inputs\.x\.shape"):
        plan.run({"x": array.asarray(pa.array([1], type=pa.int32()))})

    result = program.collect_arrays({"x": owner}, runtime=runtime)["x_view"].to_arrow()
    assert result.equals(source)
    assert result.offset == source.offset
    assert [item.address for item in result.buffers()] == [
        item.address for item in source.buffers()
    ]


def test_parallel_runs_keep_previous_outputs_stable() -> None:
    x = cf.array_input("x", dtype="float64", shape=(None,))
    midpoint = array.ta.bbands(x, time_period=2).real_middle_band
    graph = cf.Program(
        "bands", mode="batch", outputs={"square": (midpoint + x) * (midpoint + x)}
    ).prepare_arrays(runtime=_runtime())
    first = array.from_numpy(np.arange(1.0, 6.0))
    second = array.from_numpy(np.arange(6.0, 11.0))
    previous = graph.run({"x": first})["square"].to_arrow()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = tuple(
            pool.map(
                lambda x: graph.run({"x": x})["square"].to_arrow(), (first, second)
            )
        )

    assert previous.to_pylist() == [None, 12.25, 30.25, 56.25, 90.25]
    assert results[0].equals(previous)
    assert results[1].to_pylist() == [None, 182.25, 240.25, 306.25, 380.25]


def test_prepare_arrays_requires_registered_runtime() -> None:
    x = cf.array_input("x", dtype="float64", shape=(None,))
    program = cf.Program("registration", mode="batch", outputs={"x": x})
    with pytest.raises(cf.CompileError, match="register_native"):
        program.prepare_arrays(runtime=cf.Runtime())


def test_adaptive_and_nested_ta_arrays_match_eager() -> None:
    x = cf.array_input("x", dtype="float64", shape=(None,))
    periods = cf.array_input("periods", dtype="float64", shape=(None,))
    k = array.ta.stochrsi(x, time_period=3, fast_k_period=3, fast_d_period=2).fast_k
    program = cf.Program(
        "mixed_windows",
        mode="batch",
        outputs={
            "value": array.ta.mavp(x, periods, max_period=4),
            "oscillator": k,
            "average": array.ta.sma(x * 2.0, time_period=3),
        },
    )
    values = array.from_numpy(np.array([8.0, 3.0, 5.0, 1.0, 4.0, 2.0, 9.0, 7.0]))
    windows = array.from_numpy(np.array([2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 2.0, 3.0]))
    result = program.collect_arrays(
        {"x": values, "periods": windows}, runtime=_runtime()
    )

    assert (
        result["value"]
        .to_arrow()
        .equals(array.ta.mavp(values, windows, max_period=4).to_arrow())
    )
    assert (
        result["oscillator"]
        .to_arrow()
        .equals(
            array.ta.stochrsi(
                values, time_period=3, fast_k_period=3, fast_d_period=2
            ).fast_k.to_arrow()
        )
    )
    doubled = array.from_numpy(2.0 * values.to_numpy(copy=False))
    assert (
        result["average"]
        .to_arrow()
        .equals(array.ta.sma(doubled, time_period=3).to_arrow())
    )


def test_symbolic_ta_requires_the_prepared_batch_entry_point() -> None:
    x = cf.array_input("x", dtype="float64", shape=(None,))
    result = array.ta.sma(x, time_period=2)
    runtime = _runtime()
    program = cf.Program("sma", mode="batch", outputs={"average": result})
    with pytest.raises(cf.CompileError, match="Program.prepare_arrays"):
        program.compile_batch(runtime)
    with pytest.raises(ValueError, match="require a batch program"):
        program.for_mode("stream")
