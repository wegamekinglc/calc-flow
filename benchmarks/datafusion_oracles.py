"""Independent NumPy checks for the Python DataFusion benchmark fixtures."""

from __future__ import annotations

import numpy as np
import pyarrow as pa


def _require(condition: object, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _assert_schema(
    output: pa.Table,
    expected: tuple[tuple[str, pa.DataType, bool], ...],
    label: str,
) -> None:
    actual = [(field.name, field.type, field.nullable) for field in output.schema]
    _require(actual == list(expected), f"{label} output schema changed: {actual}")


def _assert_values(output: pa.Table, name: str, expected: np.ndarray) -> None:
    column = output[name]
    _require(column.null_count == 0, f"{name} unexpectedly contains nulls")
    values = np.asarray(expected)
    actual = column.to_numpy(zero_copy_only=False)
    if pa.types.is_boolean(column.type):
        np.testing.assert_array_equal(actual, values.astype(bool))
    elif pa.types.is_integer(column.type):
        np.testing.assert_array_equal(actual, values.astype(actual.dtype))
    elif pa.types.is_floating(column.type):
        np.testing.assert_allclose(actual, values, rtol=1e-10, atol=1e-10)
    else:
        raise AssertionError(f"unexpected output type {column.type}")


def _sorted_by_id(table: pa.Table) -> pa.Table:
    order = np.argsort(table["id"].to_numpy())
    return table.take(pa.array(order, type=pa.uint64()))


def _assert_source_columns(output: pa.Table, fact: pa.Table) -> None:
    for field in fact.schema:
        _assert_values(
            output, field.name, fact[field.name].to_numpy(zero_copy_only=False)
        )


def validate_projection(output: pa.Table, fact: pa.Table) -> None:
    _assert_schema(
        output,
        (
            ("id", pa.int64(), True),
            ("gross", pa.int64(), True),
        ),
        "projection",
    )
    output = _sorted_by_id(output)
    fact = _sorted_by_id(fact)
    _assert_values(output, "id", fact["id"].to_numpy())
    _assert_values(
        output,
        "gross",
        fact["amount"].to_numpy() * fact["quantity"].to_numpy(),
    )


def validate_filter(output: pa.Table, fact: pa.Table) -> None:
    mask = fact["selected"].to_numpy(zero_copy_only=False)
    _assert_schema(
        output,
        (
            ("id", pa.int64(), True),
            ("amount", pa.int64(), True),
        ),
        "filter",
    )
    _require(output.num_rows == int(mask.sum()), "filter output row count changed")
    output = _sorted_by_id(output)
    expected = _sorted_by_id(fact.filter(pa.array(mask, type=pa.bool_())))
    _assert_values(output, "id", expected["id"].to_numpy())
    _assert_values(output, "amount", expected["amount"].to_numpy())


def validate_group_by(output: pa.Table, fact: pa.Table) -> None:
    groups = fact["group_id"].to_numpy()
    amounts = fact["amount"].to_numpy()
    keys, inverse = np.unique(groups, return_inverse=True)
    totals = np.bincount(inverse, weights=amounts).astype(np.int64)
    _assert_schema(
        output,
        (
            ("group_id", pa.int64(), True),
            ("total", pa.int64(), True),
        ),
        "group-by",
    )
    actual_groups = output["group_id"].to_numpy()
    order = np.argsort(actual_groups)
    np.testing.assert_array_equal(actual_groups[order], keys)
    np.testing.assert_array_equal(output["total"].to_numpy()[order], totals)


def validate_join(output: pa.Table, fact: pa.Table, dimension: pa.Table) -> None:
    fact_groups = fact["group_id"].to_numpy()
    dimension_groups = dimension["group_id"].to_numpy()
    dimension_order = np.argsort(dimension_groups)
    sorted_groups = dimension_groups[dimension_order]
    positions = np.searchsorted(sorted_groups, fact_groups)
    _require(
        np.array_equal(sorted_groups[positions], fact_groups),
        "join dimension keys do not cover every fact key",
    )
    multipliers = dimension["multiplier"].to_numpy()[dimension_order][positions]
    expected = fact["amount"].to_numpy() * multipliers
    _assert_schema(
        output,
        (
            ("id", pa.int64(), True),
            ("adjusted", pa.int64(), True),
        ),
        "join",
    )
    fact_order = np.argsort(fact["id"].to_numpy())
    actual_ids = output["id"].to_numpy()
    actual_order = np.argsort(actual_ids)
    _require(
        np.array_equal(fact["id"].to_numpy()[fact_order], actual_ids[actual_order]),
        "join output IDs changed",
    )
    np.testing.assert_array_equal(
        expected[fact_order], output["adjusted"].to_numpy()[actual_order]
    )


def validate_window(output: pa.Table, fact: pa.Table) -> None:
    _assert_schema(
        output,
        (
            ("id", pa.int64(), True),
            ("position", pa.uint64(), False),
        ),
        "window",
    )
    fact_ids = fact["id"].to_numpy()
    actual_ids = output["id"].to_numpy()
    fact_order = np.argsort(fact_ids)
    sorted_fact_ids = fact_ids[fact_order]
    _require(np.array_equal(np.sort(actual_ids), sorted_fact_ids), "window IDs changed")
    positions = np.searchsorted(sorted_fact_ids, actual_ids)
    _require(
        np.array_equal(sorted_fact_ids[positions], actual_ids),
        "window output contains unknown IDs",
    )
    rows = fact_order[positions]
    groups = fact["group_id"].to_numpy()[rows]
    amounts = fact["amount"].to_numpy()[rows]
    row_numbers = output["position"].to_numpy()
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    sorted_amounts = amounts[order]
    sorted_positions = row_numbers[order]
    boundaries = np.r_[
        0,
        np.flatnonzero(sorted_groups[1:] != sorted_groups[:-1]) + 1,
        len(sorted_groups),
    ]
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        group_positions = sorted_positions[start:end]
        np.testing.assert_array_equal(
            np.sort(group_positions),
            np.arange(1, end - start + 1, dtype=group_positions.dtype),
        )
        group_amounts = sorted_amounts[start:end]
        ordered_amounts = np.sort(group_amounts)
        lower = np.searchsorted(ordered_amounts, group_amounts, side="left") + 1
        upper = np.searchsorted(ordered_amounts, group_amounts, side="right")
        _require(
            np.all((group_positions >= lower) & (group_positions <= upper)),
            "window row numbers do not match the amount ordering",
        )


def validate_expression(
    output: pa.Table,
    fact: pa.Table,
    name: str,
    expected: np.ndarray,
) -> None:
    _assert_schema(
        output,
        (
            *((field.name, field.type, field.nullable) for field in fact.schema),
            (name, pa.int64(), True),
        ),
        "expression",
    )
    order = np.argsort(fact["id"].to_numpy())
    output = _sorted_by_id(output)
    fact = fact.take(pa.array(order, type=pa.uint64()))
    _assert_source_columns(output, fact)
    _assert_values(output, name, np.asarray(expected)[order])
