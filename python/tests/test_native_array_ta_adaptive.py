from __future__ import annotations

import hashlib
import struct

import pyarrow as pa
import pytest

from calc_flow import ConfigError, array


def _values(values: list[float | None]) -> array.NativeArray:
    return array.from_arrow(pa.array(values, type=pa.float64()))


def _limit(size: int) -> array.ArrayExecutionOptions:
    return array.ArrayExecutionOptions(max_allocation_bytes=size)


def _output_bytes(n: int, columns: int, prefix: int) -> int:
    return columns * (8 * n + struct.calcsize("P")) + ((n + 7) // 8 if prefix else 0)


def test_mavp_clamps_and_truncates_periods_at_the_output_rows() -> None:
    prices = pa.array([-9.0, *range(1, 9)]).slice(1)
    periods = pa.array([1.0, 1.0, 1.0, 1e300, 1.9, 3.9, -1e300, 2.1])
    expected = [None, None, None, 2.5, 4.5, 5.0, 6.5, 7.5]
    plan = array.ta.mavp.prepare(min_period=2, max_period=4)
    assert plan.lookback == 3
    assert (
        plan(array.from_arrow(prices), array.from_arrow(periods)).to_arrow().to_pylist()
        == expected
    )
    required = _output_bytes(8, 1, 3) + 96
    assert (
        array.ta.mavp(
            prices, periods, min_period=2, max_period=4, execution=_limit(required)
        )
        .to_arrow()
        .to_pylist()
        == expected
    )
    with pytest.raises(ConfigError, match=r"scratch\.bytes"):
        array.ta.mavp(
            prices, periods, min_period=2, max_period=4, execution=_limit(required - 1)
        )


@pytest.mark.parametrize("min_period,max_period", [(1, 1), (1, 3)])
def test_mavp_constant_effective_period_has_one_scratch_vector(
    min_period: int, max_period: int
) -> None:
    prices = _values([1, 2, 3, 4, 5])
    periods = _values([4, 5, 1.1, 1.9, 1.0])
    prefix = max_period - 1
    required = _output_bytes(5, 1, prefix) + 4 * (5 - prefix)
    result = array.ta.mavp(
        prices,
        periods,
        min_period=min_period,
        max_period=max_period,
        execution=_limit(required),
    )
    assert result.to_arrow().to_pylist() == [None] * prefix + [1, 2, 3, 4, 5][prefix:]
    with pytest.raises(ConfigError, match=r"scratch\.bytes"):
        array.ta.mavp(
            prices,
            periods,
            min_period=min_period,
            max_period=max_period,
            execution=_limit(required - 1),
        )


def test_stochrsi_smoothed_outputs_and_shared_mask() -> None:
    prices = _values([1, 2, 1, 2, 1, 2])
    options = dict(time_period=2, fast_k_period=2, fast_d_period=2)
    plan = array.ta.stochrsi.prepare(**options)
    assert plan.lookback == 4
    required = _output_bytes(6, 2, 4) + 56
    for result in (
        plan(prices),
        array.ta.stochrsi(prices, **options, execution=_limit(required)),
    ):
        k, d = result.fast_k.to_arrow(), result.fast_d.to_arrow()
        assert k.to_pylist()[:4] == d.to_pylist()[:4] == [None] * 4
        assert k.to_pylist()[4:] == pytest.approx([0, 100])
        assert d.to_pylist()[4:] == pytest.approx([50, 50])
        assert k.buffers()[0].address == d.buffers()[0].address
    with pytest.raises(ConfigError, match=r"scratch\.bytes"):
        array.ta.stochrsi(prices, **options, execution=_limit(required - 1))


def test_stochrsi_unit_windows_and_flat_ranges() -> None:
    for prices, k_period, expected in (
        ([1, 2, 1, 2], 1, [None, None, 0, 0]),
        ([7, 7, 7, 7], 2, [None, None, None, 0]),
    ):
        result = array.ta.stochrsi(
            _values(prices), time_period=2, fast_k_period=k_period, fast_d_period=1
        )
        assert (
            result.fast_k.to_arrow().to_pylist()
            == result.fast_d.to_arrow().to_pylist()
            == expected
        )


@pytest.mark.parametrize("name,columns,prefix", [("mavp", 1, 29), ("stochrsi", 2, 20)])
def test_adaptive_short_inputs_need_no_scratch(
    name: str, columns: int, prefix: int
) -> None:
    function = getattr(array.ta, name)
    assert function.prepare().lookback == prefix
    for n in (0, prefix - 1, prefix):
        values = _values([2.0] * n)
        inputs = (values, values) if name == "mavp" else (values,)
        result = function(
            *inputs, execution=_limit(_output_bytes(n, columns, min(n, prefix)))
        )
        for item in (result,) if columns == 1 else result:
            assert item.to_arrow().to_pylist() == [None] * n


def test_default_scratch_matches_the_pinned_kernel_probe() -> None:
    n = 1024
    prices = _values([80 + ((i * 37 + i * i % 137) % 367) / 16 for i in range(n)])
    periods = _values([float(2 + i % 28) for i in range(n)])
    for fn, inputs, columns, prefix, scratch, hashes in (
        (
            array.ta.mavp,
            (prices, periods),
            1,
            29,
            16036,
            ("5a4852f9c1df5b5458939282ae51d93105e9ba2ba1e6f880f924be40b7f58070",),
        ),
        (
            array.ta.stochrsi,
            (prices,),
            2,
            20,
            16128,
            (
                "e4810b190781f8f47ad012e53e0856b2817151469aba94fcd4aaac4f833bdd0c",
                "edaf8ee5a3fa8a92f2a205e7d1971d182090fc65fa1e89d902fdd3ffe4f3aca8",
            ),
        ),
    ):
        total = _output_bytes(n, columns, prefix) + scratch
        result = fn(*inputs, execution=_limit(total))
        owners = (result,) if columns == 1 else result
        for owner, expected in zip(owners, hashes):
            arrow = owner.to_arrow()
            assert arrow.null_count == prefix
            values = arrow.slice(prefix).to_numpy(zero_copy_only=True)
            assert (
                hashlib.sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()
                == expected
            )
        with pytest.raises(ConfigError, match=r"scratch\.bytes"):
            fn(*inputs, execution=_limit(total - 1))


def test_adaptive_rejects_invalid_parameters_and_input() -> None:
    mavp = array.ta.mavp
    stochrsi = array.ta.stochrsi
    for field, value in (
        ("min_period", 0),
        ("max_period", 10001),
        ("max_period", 2**90),
        ("ma_type", 1),
    ):
        with pytest.raises(ConfigError, match=rf"options\.{field}"):
            mavp.prepare(**{field: value})
    with pytest.raises(ConfigError, match=r"options\.min_period"):
        mavp.prepare(min_period=4, max_period=2)
    for field, value in (
        ("time_period", 1),
        ("fast_k_period", 100001),
        ("fast_d_period", 10001),
        ("fast_d_ma_type", 1),
    ):
        with pytest.raises(ConfigError, match=rf"options\.{field}"):
            stochrsi.prepare(**{field: value})
    with pytest.raises(ConfigError, match=r"inputs\.periods\.shape"):
        mavp(_values([1, 2]), _values([1]))
    with pytest.raises(ConfigError, match=r"inputs\.periods\[0\]"):
        mavp(_values([1, None]), _values([float("inf"), 2]))
    with pytest.raises(ConfigError, match=r"inputs\.real\[0\]"):
        stochrsi(_values([float("nan")]))


def test_adaptive_work_caps_before_calling_ta() -> None:
    prices = _values([1.0] * 16000)
    periods = _values([float(1 + i % 5000) for i in range(16000)])
    with pytest.raises(ConfigError, match=r"options\.mavp\.work"):
        array.ta.mavp(prices, periods, min_period=1, max_period=5000)
    with pytest.raises(ConfigError, match=r"options\.stochrsi\.work"):
        array.ta.stochrsi(prices, time_period=2, fast_k_period=5000, fast_d_period=1)
