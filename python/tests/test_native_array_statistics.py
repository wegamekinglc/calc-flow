from __future__ import annotations

import math

import pyarrow as pa
import pytest

import calc_flow as cf
import calc_flow.array as cfa


@pytest.mark.parametrize(
    ("operation", "sql", "options", "expected"),
    [
        ("var", "var_samp", {}, 2.0),
        ("std", "stddev_samp", {}, math.sqrt(2.0)),
        ("var", "var_pop", {"ddof": 0}, 1.0),
        ("std", "stddev_pop", {"ddof": 0}, 1.0),
    ],
)
def test_dispersion_shares_table_default_null_handling(
    operation: str, sql: str, options: dict[str, int], expected: float
) -> None:
    values = pa.array([2.0, None, 4.0])
    table = cf.compute(
        pa.table({"values": values}),
        lambda source: source.sql(f"SELECT {sql}(values) AS out FROM input"),
    )
    assert table["out"].to_pylist() == pytest.approx([expected])
    eager = getattr(cfa, operation)
    array = cfa.from_arrow(values)
    assert eager(array, **options).to_arrow().to_pylist() == pytest.approx([expected])
    assert eager(array, skip_nulls=False, **options).to_arrow().to_pylist() == [None]

    runtime = cf.Runtime()
    cfa.register_native(runtime)
    source = cf.array_input("values", dtype="float64", shape=(None,))
    symbolic = getattr(source, operation)
    actual = symbolic(**options).collect_array({"values": array}, runtime=runtime)
    assert actual.to_arrow().to_pylist() == pytest.approx([expected])
    propagated = symbolic(skip_nulls=False, **options).collect_array(
        {"values": array}, runtime=runtime
    )
    assert propagated.to_arrow().to_pylist() == [None]


def test_dispersion_uses_axis_keepdims_and_f64_output() -> None:
    values = cfa.from_arrow(
        pa.array([1.0, 4.0, 7.0, 3.0, 8.0, 13.0], type=pa.float32()),
        shape=(2, 3),
    )

    rows = cfa.var(values, axis=1, keepdims=True)
    assert rows.shape == (2, 1)
    assert rows.dtype == "float64"
    assert rows.to_arrow().to_pylist() == pytest.approx([9.0, 25.0])

    columns = cfa.std(values, axis=0, ddof=0)
    assert columns.shape == (3,)
    assert columns.dtype == "float64"
    assert columns.to_arrow().to_pylist() == pytest.approx([1.0, 2.0, 3.0])


def test_dispersion_distinguishes_null_nan_and_too_few_values() -> None:
    values = cfa.from_arrow(
        pa.array([1.0, None, 4.0, 2.0, 4.0, float("nan"), 5.0, float("inf")]),
        shape=(4, 2),
    )
    result = cfa.var(values, axis=1).to_arrow()
    assert result.to_pylist()[:2] == [None, 2.0]
    assert result.null_count == 1
    assert math.isnan(result[2].as_py()) and math.isnan(result[3].as_py())

    propagated = cfa.std(values, axis=1, ddof=0, skip_nulls=False)
    assert propagated.to_arrow()[0].as_py() is None
    assert cfa.std(values, axis=1, ddof=0).to_arrow()[0].as_py() == 0
    empty = cfa.from_arrow(pa.array([], type=pa.float64()), shape=(0, 2))
    assert cfa.std(empty, axis=0).to_arrow().to_pylist() == [None, None]


def test_dispersion_is_stable_with_large_offsets_and_scales() -> None:
    offset = cfa.from_arrow(pa.array([1e16, 1e16 + 2]))
    assert cfa.var(offset).to_arrow()[0].as_py() == pytest.approx(2.0)

    extremes = cfa.from_arrow(pa.array([-1e200, 1e200]))
    assert cfa.var(extremes, ddof=0).to_arrow()[0].as_py() == float("inf")
    assert cfa.std(extremes, ddof=0).to_arrow()[0].as_py() == pytest.approx(1e200)


def test_dispersion_rejects_invalid_ddof_and_enforces_result_limits() -> None:
    values = cfa.from_arrow(pa.array([1.0, 3.0, 5.0, 7.0]), shape=(2, 2))
    with pytest.raises(TypeError, match="ddof"):
        cfa.var(values, ddof=True)
    with pytest.raises(cf.ConfigError, match="ddof"):
        cfa.std(values, ddof=2)
    with pytest.raises(cf.ConfigError, match=r"outputs\.output\.elements"):
        cfa.std(values, axis=0, execution=cfa.ArrayExecutionOptions(max_elements=1))


def test_dispersion_composes_in_native_batch_program() -> None:
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    values = cfa.from_arrow(
        pa.array([1.0, 3.0, 2.0, None], type=pa.float32()), shape=(2, 2)
    )
    source = cf.array_input("x", dtype="float32", shape=(None, 2))
    result = source.std(axis=1, keepdims=True).collect_array(
        {"x": values}, runtime=runtime
    )
    assert result.shape == (2, 1)
    assert result.to_arrow().to_pylist() == pytest.approx([math.sqrt(2), None])


@pytest.mark.parametrize(
    ("version", "function", "options", "message"),
    [
        (1, "var", {}, "require array IR2"),
        (2, "mean", {"ddof": 1}, "only var and std accept ddof"),
        (2, "std", {"ddof": 2}, "expected 0 or 1"),
        (2, "std", {"ddof": True}, "invalid typed array program"),
        (2, "std", {"ddof": None}, "invalid typed array program"),
    ],
)
def test_dispersion_ir_validates_version_and_ddof(
    version: int, function: str, options: dict[str, object], message: str
) -> None:
    import json

    from calc_flow import _native

    program = {
        "ir_version": version,
        "inputs": [{"name": "x", "dtype": "float64", "shape": [2]}],
        "nodes": [
            {"id": "x", "op": "input", "name": "x"},
            {"id": "y", "op": "reduce", "function": function, "input": "x", **options},
        ],
        "outputs": [{"name": "output", "node": "y"}],
    }
    with pytest.raises(cf.ConfigError, match=message):
        _native._infer_native_array_program(json.dumps(program))
