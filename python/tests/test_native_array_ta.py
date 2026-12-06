from __future__ import annotations

import struct

import numpy as np
import pyarrow as pa
import pytest

from calc_flow import ConfigError, array


def _values(values: list[float | None]) -> array.NativeArray:
    return array.from_arrow(pa.array(values, type=pa.float64()))


def test_bop_direct_and_prepared_share_ta_semantics() -> None:
    columns = (
        _values([2, 4, 6, 0]),
        _values([4, 5, 3, 1e-100]),
        _values([0, 5, 4, 0]),
        _values([3, 5, 8, 5e-101]),
    )
    expected = [0.25, 0, 0, 0.5]
    assert array.ta.bop(*columns).to_arrow().to_pylist() == expected
    prepared = array.ta.bop.prepare()
    assert prepared.lookback == 0
    assert prepared(*columns).to_arrow().to_pylist() == expected
    assert prepared(*(_values([]) for _ in range(4))).shape == (0,)


def test_sma_handles_short_empty_and_offset_input() -> None:
    source = pa.array([-100.0, 1.0, 2.0, 3.0, 4.0]).slice(1)
    prepared = array.ta.sma.prepare(time_period=3)
    assert prepared.lookback == 2
    assert prepared(array.from_arrow(source)).to_arrow().to_pylist() == [
        None,
        None,
        2.0,
        3.0,
    ]
    assert prepared(_values([5.0])).to_arrow().to_pylist() == [None]
    assert prepared(_values([])).to_arrow().to_pylist() == []
    assert array.ta.sma(_values([5.0]), time_period=1).to_arrow().to_pylist() == [5.0]


def test_bbands_names_and_shared_warmup_mask() -> None:
    values = _values([1.0, 2.0, 3.0, 4.0])
    options = {"time_period": 2, "nb_dev_up": 1.0, "nb_dev_dn": 3.0}
    result = array.ta.bbands(values, **options)
    prepared = array.ta.bbands.prepare(**options)(values)
    assert result.real_upper_band.to_arrow().to_pylist() == [None, 2.0, 3.0, 4.0]
    assert result.real_middle_band.to_arrow().to_pylist() == [None, 1.5, 2.5, 3.5]
    assert result.real_lower_band.to_arrow().to_pylist() == [None, 0.0, 1.0, 2.0]
    for outputs in (result, prepared):
        arrays = tuple(owner.to_arrow() for owner in outputs)
        assert len({column.buffers()[0].address for column in arrays}) == 1
        assert all(column.type == pa.float64() for column in arrays)
    for normal, cached in zip(result, prepared):
        assert normal.to_arrow().equals(cached.to_arrow())


def test_bbands_budget_charges_three_values_and_one_shared_bitmap() -> None:
    values = _values([1.0, 2.0, 3.0, 4.0])
    required = 3 * (4 * 8 + struct.calcsize("P")) + 1
    execution = array.ArrayExecutionOptions(
        max_elements=12, max_allocation_bytes=required
    )
    assert len(array.ta.bbands(values, time_period=2, execution=execution)) == 3
    low_limit = array.ArrayExecutionOptions(max_allocation_bytes=required - 1)
    with pytest.raises(ConfigError, match=r"outputs\.output\.bytes"):
        array.ta.bbands(values, time_period=2, execution=low_limit)
    low_elements = array.ArrayExecutionOptions(max_elements=11)
    with pytest.raises(ConfigError, match=r"outputs\.output\.elements"):
        array.ta.bbands(values, time_period=2, execution=low_elements)


def test_ta_rejects_invalid_parameters_inputs_and_unaudited_ma() -> None:
    assert array.ta.sma.prepare(time_period=100_000).lookback == 99_999
    assert (
        array.ta.bbands.prepare(
            time_period=10_000, nb_dev_up=3e37, nb_dev_dn=-3e37
        ).lookback
        == 9_999
    )
    with pytest.raises(ConfigError, match=r"options\.time_period"):
        array.ta.sma.prepare(time_period=0)
    with pytest.raises(ConfigError, match=r"options\.time_period"):
        array.ta.sma.prepare(time_period=100_001)
    with pytest.raises(ConfigError, match=r"options\.time_period"):
        array.ta.bbands.prepare(time_period=10_001)
    with pytest.raises(ConfigError, match=r"options\.ma_type"):
        array.ta.bbands.prepare(ma_type=1)
    with pytest.raises(ConfigError, match=r"options\.nb_dev_dn"):
        array.ta.bbands.prepare(nb_dev_dn=float("inf"))
    with pytest.raises(ConfigError, match=r"inputs\.real\[1\].*null"):
        array.ta.sma(_values([1.0, None]))
    with pytest.raises(ConfigError, match=r"inputs\.real\[0\].*finite"):
        array.ta.sma(_values([float("nan")]))
    with pytest.raises(ConfigError, match=r"inputs\.real\.dtype"):
        array.ta.sma(array.from_arrow(pa.array([1.0], type=pa.float32())))
    with pytest.raises(ConfigError, match=r"inputs\.real\.shape"):
        array.ta.sma(array.reshape(_values([1.0, 2.0]), (1, 2)))
    with pytest.raises(ConfigError, match=r"inputs\.close\.shape"):
        array.ta.bop(_values([1.0]), _values([1.0]), _values([1.0]), _values([]))


def test_bop_reports_first_bad_row_then_column_in_ohlc_order() -> None:
    opening = _values([1.0, None])
    high = _values([float("inf"), 2.0])
    low = _values([0.0, 0.0])
    close = _values([float("nan"), 1.0])
    with pytest.raises(ConfigError, match=r"inputs\.high\[0\]"):
        array.ta.bop(opening, high, low, close)


def test_bbands_rejects_a_batch_above_its_rebuild_work_limit() -> None:
    prepared = array.ta.bbands.prepare(time_period=10_000)
    with pytest.raises(ConfigError, match=r"options\.bbands\.work"):
        prepared(_values([0.0] * 13_333))


def test_ta_eager_borrows_numpy_and_arrow_inputs() -> None:
    prices = np.frombuffer(np.arange(4, dtype=np.float64).tobytes(), dtype=np.float64)
    other = pa.array([1.0, 2.0, 3.0, 4.0])
    owner = array.asarray(prices, copy=False)
    assert owner.to_arrow().buffers()[1].address == prices.ctypes.data

    result = array.ta.bop(prices, other, prices, other)
    exported = result.to_numpy(copy=False)
    np.testing.assert_array_equal(exported, np.ones(4))
    assert exported.ctypes.data == result.to_arrow().buffers()[1].address
    assert not exported.flags.writeable

    with pytest.raises(BufferError, match="writable"):
        array.ta.sma(prices.copy())
