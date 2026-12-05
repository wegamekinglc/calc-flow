from __future__ import annotations

import asyncio
from pathlib import Path

import pyarrow as pa
import pytest

import calc_flow as cf
import calc_flow.array as cfa


def _runtime() -> cf.Runtime:
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    return runtime


def _values(*values: float | None, dtype: pa.DataType | None = None) -> cfa.NativeArray:
    return cfa.from_arrow(pa.array(values, type=dtype or pa.float64()))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kernel", ["rolling_mean", "ewma"])
def test_array_session_matches_finite_collection_across_chunks(
    dtype: str, kernel: str
) -> None:
    source = cf.array_input("prices", dtype=dtype, shape=(None,))
    if kernel == "rolling_mean":
        signal = source.rolling_mean(window=3, min_periods=2)
        expected = [None, None, 2.0, None, 4.0, 6.0]
    else:
        signal = source.ewma(span=3, min_periods=2)
        expected = [None, None, 2.0, 2.0, 3.5, 5.25]
    runtime = _runtime()
    arrow_dtype = pa.type_for_alias(dtype)
    values = (1.0, None, 3.0, float("nan"), 5.0, 7.0)
    finite = signal.collect_array(
        {"prices": _values(*values, dtype=arrow_dtype)}, runtime=runtime
    )
    assert finite.to_arrow().to_pylist() == expected
    for cuts in ((0, 0, 2, 3, 6), (0, 1, 5, 5, 6), (0, 6)):
        with signal.session(runtime=runtime) as session:
            assert isinstance(session, cf.ArrayStreamSession)
            output: list[float | None] = []
            for left, right in zip(cuts, cuts[1:]):
                array = _values(*values[left:right], dtype=arrow_dtype)
                batch = cf.Batch.from_array(array, backend="native")
                emitted = session.push(batch)
                assert emitted.dtype == "float64"
                assert emitted.shape == (right - left,)
                output.extend(emitted.to_arrow().to_pylist())
            assert session.finish().shape == (0,)
        assert output == expected


@pytest.mark.parametrize("kernel", ["rolling_mean", "ewma"])
def test_array_session_checkpoint_restores_running_state(
    tmp_path: Path, kernel: str
) -> None:
    source = cf.array_input("prices", dtype="float64", shape=(None,))
    signal = (
        source.rolling_mean(window=3, min_periods=2)
        if kernel == "rolling_mean"
        else source.ewma(span=3, min_periods=2)
    )
    runtime = _runtime()
    finite = signal.collect_array(
        {"prices": _values(1.0, None, 3.0, 6.0, 7.0)}, runtime=runtime
    )
    with signal.session(
        runtime=runtime, options=cf.RunOptions(checkpoint_directory=tmp_path)
    ) as session:
        head = session.push(_values(1.0, None, 3.0))
        assert session.checkpoint() == 1

    with signal.session(
        runtime=_runtime(),
        options=cf.RunOptions(checkpoint_directory=tmp_path, restore=True),
        array_options=cfa.ArrayExecutionOptions(),
    ) as restored:
        tail = restored.push(_values(6.0, 7.0))
        assert restored.checkpoint() == 2
    assert pa.concat_arrays([head.to_arrow(), tail.to_arrow()]).equals(
        finite.to_arrow()
    )


def test_array_session_rejects_invalid_shapes_before_push_and_stays_open() -> None:
    source = cf.array_input("prices", dtype="float64", shape=(None,))
    signal = source.ewma(span=3)
    with signal.session(runtime=_runtime()) as session:
        with pytest.raises(ValueError, match=r"session\.inputs\.prices\.dtype"):
            session.push(_values(1.0, dtype=pa.float32()))
        with pytest.raises(ValueError, match=r"session\.inputs\.prices\.shape"):
            session.push(cfa.from_arrow(pa.array([1.0, 2.0]), shape=(1, 2)))
        with pytest.raises(TypeError, match=r"session\.inputs\.prices\.backend"):
            session.push(pa.array([1.0]))  # type: ignore[arg-type]
        assert session.push(_values(7.0)).to_arrow().to_pylist() == [7.0]


def test_rolling_mean_restore_keeps_repair_cadence(tmp_path: Path) -> None:
    values = [1.0] * 77
    values[61:63] = [1e32, 3e99]
    signal = cf.array_input("prices", dtype="float64", shape=(None,)).rolling_mean(
        window=3
    )
    runtime = _runtime()
    finite = signal.collect_array({"prices": _values(*values)}, runtime=runtime)
    location = cf.RunOptions(checkpoint_directory=tmp_path)

    with signal.session(runtime=runtime, options=location) as session:
        head = session.push(_values(*values[:13])).to_arrow()
        assert session.checkpoint() == 1
    with signal.session(runtime=runtime, options=location, restore=True) as restored:
        tail = restored.push(_values(*values[13:])).to_arrow()

    assert pa.concat_arrays([head, tail]).equals(finite.to_arrow())


def test_array_session_validates_scope_and_running_event_loop() -> None:
    source = cf.array_input("prices", dtype="float64", shape=(None,))
    runtime = _runtime()
    with pytest.raises(ValueError, match="one rolling"):
        source.session(runtime=runtime)
    with pytest.raises(ValueError, match="direct native array_input"):
        (source + 1.0).ewma(span=3).session(runtime=runtime)
    fixed = cf.array_input("fixed", dtype="float64", shape=(2,))
    with pytest.raises(ValueError, match="unknown length"):
        fixed.ewma(span=3).session(runtime=runtime)
    with pytest.raises(TypeError, match="integer"):
        source.ewma(span=True)
    with pytest.raises(ValueError, match="min_periods"):
        source.rolling_mean(window=2, min_periods=3)

    signal = source.ewma(span=3)
    with signal.session(runtime=runtime) as session:

        async def call() -> None:
            with pytest.raises(RuntimeError, match="inside an event loop"):
                signal.session(runtime=runtime)
            with pytest.raises(RuntimeError, match="inside an event loop"):
                session.checkpoint()
            assert session.push(_values(1.0)).to_arrow().to_pylist() == [1.0]

        asyncio.run(call())
