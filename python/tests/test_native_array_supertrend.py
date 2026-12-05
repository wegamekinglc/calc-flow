from __future__ import annotations

import struct

import numpy as np
import pyarrow as pa
import pytest

from calc_flow import ConfigError, array


def _immutable(values: list[float]) -> np.ndarray:
    return np.frombuffer(np.array(values, dtype="float64").tobytes(), dtype="float64")


def test_supertrend_hlc_reversals_preserve_types_and_shared_warmup() -> None:
    close = [10.0, 11.0, 12.0, 9.0, 8.0, 13.0, 12.0, 12.0]
    high = _immutable([price + 1 for price in close])
    low = pa.array([price - 1 for price in close])
    source_close = pa.array([-100.0, *close]).slice(1)
    direct = array.ta.supertrend(high, low, source_close, time_period=2, multiplier=1)
    owners = tuple(array.asarray(column) for column in (high, low, source_close))
    plan = array.ta.supertrend.prepare(time_period=2, multiplier=1.0)
    assert plan.lookback == 2
    assert owners[0].to_arrow().buffers()[1].address == high.ctypes.data

    # The period-2 ATR starts at 2. A fall to 9 switches to the upper band
    # at 12, then the recovery to 13 switches back to the lower band at 8.75.
    for result in (direct, plan(*owners)):
        line, trend = result.supertrend.to_arrow(), result.trend.to_arrow()
        assert line.type == pa.float64() and trend.type == pa.int32()
        assert line.buffers()[0].address == trend.buffers()[0].address
        assert line.to_pylist() == [None, None, 10.0, 12.0, 10.5, 8.75, 8.875, 9.4375]
        assert trend.to_pylist() == [None, None, 1, -1, -1, 1, 1, 1]


def test_supertrend_bounds_mixed_outputs_and_preserves_flat_ties() -> None:
    owner = array.asarray(pa.array([42.0] * 7))
    required = 7 * (8 + 4) + 2 * struct.calcsize("P") + 1
    plan = array.ta.supertrend.prepare(
        time_period=2,
        multiplier=0,
        execution=array.ArrayExecutionOptions(
            max_elements=14, max_allocation_bytes=required
        ),
    )
    result = plan(owner, owner, owner)
    assert result.supertrend.to_arrow().to_pylist() == [None, None] + [42.0] * 5
    assert result.trend.to_arrow().to_pylist() == [None, None] + [1] * 5

    for execution, field in (
        (array.ArrayExecutionOptions(max_allocation_bytes=required - 1), "bytes"),
        (array.ArrayExecutionOptions(max_elements=13), "elements"),
    ):
        with pytest.raises(ConfigError, match=rf"outputs\.output\.{field}"):
            array.ta.supertrend(owner, owner, owner, time_period=2, execution=execution)


def test_supertrend_rejects_invalid_input_and_short_results_keep_types() -> None:
    prep = array.ta.supertrend.prepare()
    assert prep.lookback == 10
    for size in (0, 9, 10):
        owner = array.asarray(pa.array([42.0] * size, type=pa.float64()))
        result = prep(owner, owner, owner)
        assert result.supertrend.to_arrow().to_pylist() == [None] * size
        assert result.trend.dtype == "int32"
        assert result.trend.to_arrow().to_pylist() == [None] * size

    for kwargs, field in (
        ({"time_period": 1}, "time_period"),
        ({"time_period": 100_001}, "time_period"),
        ({"multiplier": -1.0}, "multiplier"),
        ({"multiplier": float("inf")}, "multiplier"),
    ):
        with pytest.raises(ConfigError, match=rf"options\.{field}"):
            array.ta.supertrend.prepare(**kwargs)
    owner = array.asarray(pa.array([42.0, 42.0]))
    with pytest.raises(ConfigError, match=r"inputs\.low\[0\].*finite"):
        prep(owner, array.from_arrow(pa.array([float("inf"), 42.0])), owner)
    with pytest.raises(ConfigError, match=r"inputs\.close\.shape"):
        prep(owner, owner, array.from_arrow(pa.array([42.0])))
