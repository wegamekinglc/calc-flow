"""Native projections and grouped counts must preserve SQL types and nulls."""

from __future__ import annotations

import asyncio

import pyarrow as pa
import pytest

import calc_flow as cf


def _collect(builder: cf.PipelineBuilder, data: pa.Table) -> pa.Table:
    plan = builder.compile_batch()
    inputs = {"input": cf.Batch.from_pyarrow(data)}
    result = asyncio.run(plan.execute_async(inputs))
    return result.outputs["output"].to_pyarrow()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT x + (5 / 2) AS n FROM input", [3.0, 4.0]),
        ("SELECT x + (abs(-5) / 2) AS n FROM input", [3.0, 4.0]),
        ("SELECT x + (round(5) / 2) AS n FROM input", [3.0, 4.0]),
        ("SELECT round(5) AS n FROM input", [5, 5]),
        ("SELECT round(x) / 2 AS n FROM input", [0.5, 1.0]),
        ("SELECT x + (coalesce(5, 4) / 2) AS n FROM input", [3.0, 4.0]),
        ("SELECT x + ((5 * 2) / 3) AS n FROM input", [4.0, 5.0]),
        (
            "SELECT x + (CASE WHEN x = 1 THEN 3 ELSE 5 END / 2) AS n FROM input",
            [2.0, 4.0],
        ),
        (
            "SELECT x + (9223372036854775807 - 9223372036854775806) AS n FROM input",
            [2.0, 3.0],
        ),
        (
            "SELECT x + (-9223372036854775808 + 9223372036854775807) AS n FROM input",
            [0.0, 1.0],
        ),
        (
            "SELECT x + (9223372036854775809 - 9223372036854775808) AS n FROM input",
            [2.0, 3.0],
        ),
        ("SELECT x + (5.0 / 2) AS n FROM input", [3.5, 4.5]),
        ("SELECT 5 / 2 AS n FROM input", [2, 2]),
        ("SELECT 5 / 2 = 2 AS n FROM input", [True, True]),
    ],
)
def test_integer_subexpression_preserves_type_across_projections(query, expected):
    data = pa.table({"x": [1.0, 2.0], "text": ["a", "b"]})
    projection = query.removeprefix("SELECT ").removesuffix(" FROM input")

    def project(*extra):
        builder = cf.PipelineBuilder("math").expression(
            "calc", "", select=[projection, *extra]
        )
        return _collect(builder, data)["n"].combine_chunks()

    sql = cf.PipelineBuilder("arithmetic").sql("calc", query)
    typed = project("length(text) AS size")
    assert typed.equals(pa.array(expected))
    assert _collect(sql, data)["n"].combine_chunks().equals(typed)
    assert project().equals(typed)


def test_integer_division_stays_integer_in_sql_predicates():
    builder = cf.PipelineBuilder("math").sql(
        "calc", "SELECT x FROM input WHERE 5 / 2 = 2"
    )
    data = pa.table({"x": [1.0, 2.0]})
    assert _collect(builder, data).equals(data)


def test_integer_divide_by_zero_inside_float_projection():
    builder = cf.PipelineBuilder("math").expression(
        "calc", "", select=["x + (1 / 0) AS answer"]
    )
    with pytest.raises(cf.ExecutionError, match="(?i)divide by zero"):
        _collect(builder, pa.table({"x": [1.0]}))


@pytest.mark.parametrize("last", [None, 0])
def test_dictionary_value_nulls_count_as_null_even_with_valid_indices(last):
    values = pa.DictionaryArray.from_arrays(
        pa.array([0, 1, last], type=pa.int32()), pa.array(["ok", None])
    )
    data = pa.table({"id": [1, 2, 3], "k": [1, 1, 1], "v": values})

    def query(sql):
        builder = cf.PipelineBuilder("dictionary").sql("calc", sql)
        return _collect(builder, data)["answer"].to_pylist()

    expected = [1] if last is None else [1, 3]
    assert query("SELECT v IS NULL AS answer FROM input") == [False, True, last is None]
    assert query("SELECT id AS answer FROM input WHERE v IS NOT NULL") == expected
    assert query("SELECT v IS NULL AS answer FROM input WHERE id > 1") == [
        True,
        last is None,
    ]
    assert query("SELECT COUNT(v) AS answer FROM input GROUP BY k") == [len(expected)]


def test_run_end_encoded_nulls_are_evaluated_by_the_typed_plan():
    data = pa.table(
        {
            "v": pa.RunEndEncodedArray.from_arrays(
                pa.array([2, 3], type=pa.int32()), pa.array([None, "v"])
            ),
            "k": [1, 1, 1],
        }
    )
    count = cf.PipelineBuilder("runs").sql(
        "calc", "SELECT COUNT(v) AS n FROM input GROUP BY k"
    )
    nulls = cf.PipelineBuilder("runs").expression(
        "calc", "", select=["v IS NULL AS missing"]
    )
    assert _collect(count, data)["n"].to_pylist() == [1]
    assert _collect(nulls, data)["missing"].to_pylist() == [True, True, False]


def test_dictionary_nulls_survive_offsets_and_chunk_boundaries():
    indices = pa.array(([0, 1] * 4_100)[1:], type=pa.int32())
    values = pa.DictionaryArray.from_arrays(indices, pa.array(["ok", None]))
    data = pa.table({"k": [1] * len(values), "v": values}).slice(1)
    query = cf.PipelineBuilder("dictionary").sql(
        "calc", "SELECT COUNT(v) AS n FROM input GROUP BY k"
    )
    assert _collect(query, data)["n"].to_pylist() == [4_099]
    nulls = cf.PipelineBuilder("dictionary").expression(
        "calc", "", select=["v IS NULL AS missing"]
    )
    assert _collect(nulls, data)["missing"].to_pylist() == [False, True] * 4_099
