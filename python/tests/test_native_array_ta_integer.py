from __future__ import annotations

import struct

import numpy as np
import pyarrow as pa
import pytest

from calc_flow import Batch, ConfigError, array


def test_minmaxindex_preserves_absolute_latest_ties_and_nullable_int32() -> None:
    prices = pa.array([999.0, 4.0, -1.0, -1.0, 3.0, 3.0, 0.0]).slice(1)
    direct = array.ta.minmaxindex(prices, time_period=3)
    prepared = array.ta.minmaxindex.prepare(time_period=3)
    assert prepared.lookback == 2
    cached = prepared(array.asarray(prices, copy=False))
    for result in (direct, cached):
        minimum = result.min_idx.to_arrow()
        maximum = result.max_idx.to_arrow()
        assert result.min_idx.dtype == "int32"
        assert result.max_idx.dtype == "int32"
        assert minimum.to_pylist() == [None, None, 2, 2, 2, 5]
        assert maximum.to_pylist() == [None, None, 0, 3, 4, 4]
        assert minimum.buffers()[0].address == maximum.buffers()[0].address
        batch = Batch.from_array(result.max_idx, backend="native")
        assert (
            batch.array.to_arrow().buffers()[1].address == maximum.buffers()[1].address
        )
        valid = maximum.slice(2)
        view = array.asarray(valid, copy=False).to_numpy(copy=False)
        assert view.dtype == np.int32
        assert view.ctypes.data == valid.buffers()[1].address + valid.offset * 4
        assert not view.flags.writeable


def test_minmaxindex_rejects_output_and_work_budget_shortfalls() -> None:
    prices = array.from_arrow(pa.array([1.0, 2.0, 3.0]))
    required = 2 * (3 * 4 + struct.calcsize("P")) + 1
    execution = array.ArrayExecutionOptions(
        max_elements=6, max_allocation_bytes=required
    )
    assert array.ta.minmaxindex(
        prices, time_period=2, execution=execution
    ).min_idx.shape == (3,)
    too_small = array.ArrayExecutionOptions(max_allocation_bytes=required - 1)
    with pytest.raises(ConfigError, match=r"outputs\.output\.bytes"):
        array.ta.minmaxindex(prices, time_period=2, execution=too_small)
    with pytest.raises(ConfigError, match=r"options\.time_period"):
        array.ta.minmaxindex.prepare(time_period=1)
    too_much_work = array.from_arrow(pa.array([1.0] * 15_000))
    with pytest.raises(ConfigError, match=r"options\.minmaxindex\.work"):
        array.ta.minmaxindex(too_much_work, time_period=10_000)


def test_cdlengulfing_publishes_positive_negative_and_neutral_int32_codes() -> None:
    opening = [10.0, 10.0, 7.0, 15.0, 11.0, 12.0, 10.0]
    close = [11.0, 8.0, 14.0, 6.0, 12.0, 10.0, 14.0]
    pairs = list(zip(opening, close))
    high = [max(left, right) + 1 for left, right in pairs]
    low = [min(left, right) - 1 for left, right in pairs]
    candles = tuple(pa.array(column) for column in (opening, high, low, close))
    direct = array.ta.cdlengulfing(*candles)
    prepared = array.ta.cdlengulfing.prepare()
    assert prepared.lookback == 2
    cached = prepared(*(array.asarray(column, copy=False) for column in candles))
    for native in (direct, cached):
        assert native.dtype == "int32"
        assert native.to_arrow().to_pylist() == [None, None, 100, -100, 0, -80, 80]
        native_zero = array.from_arrow(pa.array([0], type=pa.int32()), shape=())
        assert array.greater(native, native_zero).to_arrow().to_pylist() == [
            None,
            None,
            True,
            False,
            False,
            False,
            True,
        ]


def test_ta_int32_results_keep_the_dtype_before_warmup() -> None:
    empty = array.from_arrow(pa.array([], type=pa.float64()))
    short = array.from_arrow(pa.array([2.0]))
    outputs = array.ta.minmaxindex(short, time_period=2)
    for item in outputs:
        assert item.dtype == "int32"
        assert item.to_arrow().to_pylist() == [None]
    candles = array.ta.cdlengulfing(empty, empty, empty, empty)
    assert candles.dtype == "int32"
    assert candles.to_arrow().to_pylist() == []


def test_cdlengulfing_validates_unused_high_low_before_computing() -> None:
    ok = pa.array([2.0, 3.0, 4.0])
    with pytest.raises(ConfigError, match=r"inputs\.low\[1\]"):
        array.ta.cdlengulfing(ok, ok, pa.array([1.0, float("inf"), 1.0]), ok)
