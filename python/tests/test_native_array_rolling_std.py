from __future__ import annotations

import math
from pathlib import Path

import pyarrow as pa
import pytest

import calc_flow as cf
from calc_flow import ConfigError
from calc_flow import array as cfa


def test_rolling_std_counts_valid_samples_in_a_fixed_row_window() -> None:
    values = cfa.from_arrow(
        pa.array([1.0, None, 3.0, math.nan, 5.0, math.inf, 7.0, 9.0, 11.0])
    )

    result = cfa.rolling_std(values, window=3, min_periods=2)
    output = result.to_arrow().to_pylist()

    assert result.dtype == "float64"
    assert result.shape == (9,)
    assert output[:5] == [None, None, math.sqrt(2), None, math.sqrt(2)]
    assert all(math.isnan(value) for value in output[5:8])
    assert output[8] == 2.0
    population = cfa.rolling_std(values, window=1, ddof=0).to_arrow().to_pylist()
    assert population[:5] == [0.0, None, 0.0, None, 0.0]


def test_rolling_std_charges_output_and_state() -> None:
    values = cfa.from_arrow(pa.array([1.0, 2.0]))

    with pytest.raises(ConfigError, match=r"outputs\.output\.elements"):
        cfa.rolling_std(
            values, window=2, execution=cfa.ArrayExecutionOptions(max_elements=1)
        )


def test_rolling_std_recomputes_dispersion_after_a_large_sample_leaves() -> None:
    values = cfa.from_arrow(pa.array([1e8, 0.0, 1.0, 2.0]))
    result = cfa.rolling_std(values, window=2).to_arrow().to_pylist()

    assert result[0] is None
    assert result[1:] == pytest.approx(
        [1e8 / math.sqrt(2), math.sqrt(0.5), math.sqrt(0.5)]
    )


def test_rolling_std_scales_a_window_with_extreme_finite_values() -> None:
    values = cfa.from_arrow(pa.array([1e154, 0.0, 5e153]))
    result = cfa.rolling_std(values, window=3).to_arrow().to_pylist()

    assert result[0] is None
    assert result[1:] == pytest.approx([1e154 / math.sqrt(2), 5e153])


def test_rolling_std_scales_symmetric_tiny_offsets() -> None:
    tiny = 1e-200
    values = cfa.from_arrow(pa.array([0.0, -tiny, tiny]))
    result = cfa.rolling_std(values, window=3).to_arrow().to_pylist()

    assert result[0] is None
    assert result[1:] == pytest.approx([tiny / math.sqrt(2), tiny], abs=0.0)


@pytest.mark.parametrize("cut", [3, 4, 5])
def test_rolling_std_restore_keeps_tiny_changes_until_they_leave(
    cut: int, tmp_path: Path
) -> None:
    tiny = 1e-200
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    source = cf.array_input("prices", dtype="float64", shape=(None,))
    signal = source.rolling_std(window=4)
    values = pa.array([0.0, -tiny, None, tiny, tiny, tiny, tiny])
    expected_tail = [tiny, math.sqrt(4 / 3) * tiny, 0.0, 0.0]
    location = cf.RunOptions(checkpoint_directory=tmp_path)

    with signal.session(runtime=runtime, options=location) as session:
        session.push(cfa.from_arrow(values.slice(0, cut)))
        session.checkpoint()

    with signal.session(runtime=runtime, options=location, restore=True) as session:
        result = session.push(cfa.from_arrow(values.slice(cut))).to_arrow().to_pylist()

    assert result == pytest.approx(expected_tail[cut - 3 :], abs=0.0)


def test_rolling_std_collects_and_restores_bit_identically(tmp_path: Path) -> None:
    inputs = [1e12 + float((index * 17) % 41) for index in range(155)]
    inputs[20:23] = [math.nan, math.nan, math.nan]
    values = pa.array(inputs)
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    source = cf.array_input("prices", dtype="float64", shape=(None,))
    signal = source.rolling_std(window=11, min_periods=4)
    finite = signal.collect_array({"prices": cfa.from_arrow(values)}, runtime=runtime)
    eager = cfa.rolling_std(cfa.from_arrow(values), window=11, min_periods=4)
    assert finite.to_arrow().equals(eager.to_arrow())

    location = cf.RunOptions(checkpoint_directory=tmp_path)
    with signal.session(runtime=runtime, options=location) as session:
        first = session.push(cfa.from_arrow(values.slice(0, 73))).to_arrow()
        assert session.checkpoint() == 1

    with signal.session(runtime=runtime, options=location, restore=True) as restored:
        assert restored.push(cfa.from_arrow(values.slice(0, 0))).shape == (0,)
        second = restored.push(cfa.from_arrow(values.slice(73))).to_arrow()
        assert restored.checkpoint() == 2

    assert pa.concat_arrays([first, second]).equals(finite.to_arrow())


def test_axis_standard_deviation_composes_with_matrix_broadcast() -> None:
    data = cfa.from_arrow(pa.array([1.0, 2.0, 3.0, 5.0, 10.0, 15.0]), shape=(2, 3))
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    x = cf.array_input("x", dtype="float64", shape=(None, 3))
    standardized = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    values = standardized.collect_array({"x": data}, runtime=runtime)
    assert values.shape == (2, 3)
    assert values.to_arrow().to_pylist() == pytest.approx([-1.0, 0.0, 1.0] * 2)
