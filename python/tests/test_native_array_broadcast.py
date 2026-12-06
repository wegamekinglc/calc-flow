from __future__ import annotations

import asyncio
import json
import struct

import pyarrow as pa
import pytest

import calc_flow as cf
from calc_flow import array as cfa


@pytest.mark.parametrize(
    ("shape", "offsets", "expected"),
    [
        ((3,), [1.0, 2.0, 3.0], [0.0, None, 6.0, 15.0, 23.0, 33.0]),
        ((1, 3), [1.0, 2.0, 3.0], [0.0, None, 6.0, 15.0, 23.0, 33.0]),
        ((2, 1), [1.0, 2.0], [0.0, None, 8.0, 14.0, 23.0, 34.0]),
    ],
)
def test_matrix_broadcast_preserves_nulls_and_operand_order(
    shape: tuple[int, ...], offsets: list[float], expected: list[float | None]
) -> None:
    matrix = cfa.from_arrow(
        pa.array([0.0, 1.0, None, 9.0, 16.0, 25.0, 36.0]).slice(1),
        shape=(2, 3),
    )
    offset = cfa.from_arrow(pa.array(offsets, type=pa.float32()), shape=shape)

    output = cfa.subtract(matrix, offset)
    reverse = cfa.subtract(offset, matrix)

    assert output.shape == reverse.shape == (2, 3)
    assert output.dtype == reverse.dtype == "float64"
    assert output.to_arrow().to_pylist() == expected
    assert reverse.to_arrow().to_pylist() == [
        -value if value is not None else None for value in expected
    ]


def test_matrix_broadcast_preserves_three_operand_selection_and_kleene_logic() -> None:
    rows = cfa.from_arrow(pa.array([False, True]), shape=(2, 1))
    columns = cfa.from_arrow(pa.array([True, None, False]))
    first = cfa.from_arrow(pa.array([5.0]))
    second = cfa.from_arrow(pa.array([6.0, 7.0, 8.0]))
    predicate = cfa.logical_or(columns, rows)

    assert predicate.shape == (2, 3)
    assert predicate.to_arrow().to_pylist() == [True, None, False, True, True, True]
    assert cfa.where_(predicate, first, second).to_arrow().to_pylist() == [
        5.0,
        7.0,
        8.0,
        5.0,
        5.0,
        5.0,
    ]
    assert cfa.where_(
        columns, first, cfa.from_arrow(pa.array([9.0, 10.0]), shape=(2, 1))
    ).to_arrow().to_pylist() == [5.0, 9.0, 9.0, 5.0, 10.0, 10.0]
    assert cfa.greater(
        second, cfa.from_arrow(pa.array([6.0, 7.0]), shape=(2, 1))
    ).to_arrow().to_pylist() == [False, True, True, False, False, True]


def test_matrix_broadcast_checks_empty_axes_and_expanded_output_budget() -> None:
    vector = cfa.from_arrow(pa.array([1.0, 2.0, 3.0]))
    empty = cfa.from_arrow(pa.array([], type=pa.float64()), shape=(0, 3))
    empty_columns = cfa.from_arrow(pa.array([], type=pa.float64()), shape=(2, 0))
    single_column = cfa.from_arrow(pa.array([1.0, 2.0]), shape=(2, 1))

    assert cfa.add(empty, vector).shape == (0, 3)
    assert cfa.add(empty_columns, single_column).shape == (2, 0)
    with pytest.raises(cf.ConfigError, match="inputs.right.shape"):
        cfa.add(empty, single_column)
    with pytest.raises(cf.ConfigError, match="outputs.output.elements"):
        cfa.add(
            vector,
            single_column,
            execution=cfa.ArrayExecutionOptions(max_elements=5),
        )
    with pytest.raises(cf.ConfigError, match="outputs.output.bytes"):
        cfa.add(
            vector,
            single_column,
            execution=cfa.ArrayExecutionOptions(max_allocation_bytes=47),
        )


def test_array_expr_broadcast_infers_and_validates_dynamic_extents() -> None:
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    matrix = cf.array_input("matrix", dtype="float64", shape=(None, None))
    offsets = cf.array_input("offsets", dtype="float64", shape=(3,))
    centered = matrix - matrix.mean(axis=1, keepdims=True) + offsets
    data = cfa.from_arrow(pa.array([1.0, 2.0, 3.0, 6.0, 8.0, 10.0]), shape=(2, 3))
    vector = cfa.from_arrow(pa.array([2.0, 3.0, 4.0]))

    output = centered.collect_array(
        {"matrix": data, "offsets": vector}, runtime=runtime
    )
    assert output.shape == (2, 3)
    assert output.to_arrow().to_pylist() == [1.0, 3.0, 5.0, 0.0, 3.0, 6.0]

    incompatible = cfa.reshape(data, (3, 2))
    with pytest.raises(cf.CalcFlowError, match="operand extents"):
        centered.collect_array(
            {"matrix": incompatible, "offsets": vector}, runtime=runtime
        )


def test_ir_where_infers_matrix_axes_before_combining_vectors() -> None:
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    inputs = [
        {"name": "cond", "dtype": "bool", "shape": [3]},
        {"name": "yes", "dtype": "float64", "shape": [1]},
        {"name": "no", "dtype": "float64", "shape": [None, 1]},
    ]
    program = {
        "ir_version": 2,
        "inputs": inputs,
        "nodes": [
            *[
                {"id": item["name"], "op": "input", "name": item["name"]}
                for item in inputs
            ],
            {
                "id": "selected",
                "op": "where",
                "condition": "cond",
                "if_true": "yes",
                "if_false": "no",
            },
        ],
        "outputs": [{"name": "output", "node": "selected"}],
    }
    result = json.loads(runtime._infer_native_array_program(json.dumps(program)))

    assert result["outputs"] == [
        {
            "name": "output",
            "node": "selected",
            "dtype": "float64",
            "shape": [None, 3],
        }
    ]


def test_ir_where_runs_with_nullable_predicate_at_exact_output_budget() -> None:
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    program = {
        "ir_version": 2,
        "inputs": [{"name": "input", "dtype": "bool", "shape": [3]}],
        "nodes": [
            {"id": "cond", "op": "input", "name": "input"},
            {"id": "yes", "op": "literal", "dtype": "float64", "value": 5.0},
            {"id": "no", "op": "literal", "dtype": "float64", "value": 9.0},
            {
                "id": "selected",
                "op": "where",
                "condition": "cond",
                "if_true": "yes",
                "if_false": "no",
            },
        ],
        "outputs": [
            {"name": "output", "node": "selected", "dtype": "float64", "shape": [3]}
        ],
        "execution": {"max_allocation_bytes": 5 * 8 + struct.calcsize("P")},
    }
    plan = (
        cf.PipelineBuilder("native-selection")
        .external("calc", "native", "array_expr", "1", program)
        .compile_batch(runtime)
    )
    predicate = cfa.from_arrow(pa.array([True, None, False]))
    batch = cf.Batch.from_array(predicate, backend="native")
    output = plan.execute({"input": batch}).outputs["output"].array.to_arrow()

    assert output.to_pylist() == [5.0, 9.0, 9.0]
    assert output.buffers()[0] is None


def test_rowwise_broadcast_can_attach_in_batch_and_stream() -> None:
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    rows = cf.table_input(
        "rows", schema=(cf.Field("x", "float64"), cf.Field("y", "float64"))
    )
    matrix = cf.linalg.from_columns(rows, columns=("x", "y"), backend="native")
    centered = matrix - matrix.mean(axis=1, keepdims=True)
    attached = cf.table.attach_columns(rows, centered, names=("cx", "cy"))
    stream = cf.Program("centered_rows", mode="stream", outputs={"values": attached})
    data = pa.table({"x": [1.0, 3.0, 10.0], "y": [5.0, 3.0, 2.0]})
    expected = data.append_column("cx", pa.array([-2.0, 0.0, 4.0])).append_column(
        "cy", pa.array([2.0, 0.0, -4.0])
    )

    async def collect() -> pa.Table:
        async with stream.stream(
            {"rows": [data.slice(0, 1), data.slice(1)]},
            runtime=runtime,
            config=cf.StreamRuntimeConfig(checkpointing=False),
        ) as batches:
            return pa.concat_tables([output.table async for output in batches])

    assert attached.collect({"rows": data}, runtime=runtime).equals(expected)
    assert asyncio.run(collect()).equals(expected)


def test_row_vector_cannot_be_reinterpreted_as_columns_on_attachment() -> None:
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    rows = cf.table_input(
        "rows", schema=(cf.Field("x", "float64"), cf.Field("y", "float64"))
    )
    matrix = cf.linalg.from_columns(rows, columns=("x", "y"), backend="native")
    centered = matrix - matrix.mean(axis=1)
    attached = cf.table.attach_columns(rows, centered, names=("cx", "cy"))
    data = pa.table({"x": [1.0, 3.0], "y": [5.0, 3.0]})

    with pytest.raises(cf.CompileError, match="origin|lineage|row correspondence"):
        attached.collect({"rows": data}, runtime=runtime)
