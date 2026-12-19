from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

import calc_flow as cf
import calc_flow.array as cfa


@pytest.mark.parametrize("record_batch", [False, True])
def test_arrow_table_roundtrip_keeps_offsets_and_metadata(record_batch: bool) -> None:
    values = pa.array([0, 1, None, 3], type=pa.int64()).slice(1)
    schema = pa.schema(
        [pa.field("x", pa.int64(), metadata={"unit": "count"})],
        metadata={"producer": "roundtrip"},
    )
    record = pa.RecordBatch.from_arrays([values], schema=schema)
    source = record if record_batch else pa.Table.from_batches([record])

    result = cf.Batch.from_pyarrow(source).to_pyarrow()
    assert result.schema.equals(schema, check_metadata=True)
    assert result.to_pydict() == {"x": [1, None, 3]}
    column = result["x"].chunk(0)
    assert (
        column.buffers()[1].address + 8 * column.offset
        == values.buffers()[1].address + 8 * values.offset
    )
    assert cf.compute(source, lambda t: t.select(y=t["x"] + 1)).to_pydict() == {
        "y": [2, None, 4]
    }


@pytest.mark.parametrize("record_batch", [False, True])
@pytest.mark.parametrize("location", ["schema", "field", "nested"])
def test_arrow_roundtrip_preserves_non_utf8_metadata(
    record_batch: bool, location: str
) -> None:
    metadata = {b"\xff": b"\xfe"}
    data_type = (
        pa.struct([pa.field("nested", pa.int64(), metadata=metadata)])
        if location == "nested"
        else pa.int64()
    )
    schema = pa.schema(
        [
            pa.field(
                "x",
                data_type,
                metadata=metadata if location == "field" else None,
            )
        ],
        metadata=metadata if location == "schema" else None,
    )
    values = [{"nested": 1}] if location == "nested" else [1]
    record = pa.RecordBatch.from_arrays(
        [pa.array(values, type=data_type)], schema=schema
    )
    source = record if record_batch else pa.Table.from_batches([record])

    result = cf.Batch.from_pyarrow(source).to_pyarrow()
    assert result.schema.equals(schema, check_metadata=True)
    assert result.to_pydict() == {"x": values}
    assert source.schema.equals(schema, check_metadata=True)


@pytest.mark.parametrize("record_batch", [False, True])
def test_non_utf8_metadata_preserves_zero_column_row_counts(record_batch: bool) -> None:
    record = (
        pa.record_batch([pa.array([1, 2])], names=["placeholder"])
        .select([])
        .replace_schema_metadata({b"\xff": b"\xfe"})
    )
    source = record if record_batch else pa.Table.from_batches([record])

    result = cf.Batch.from_pyarrow(source).to_pyarrow()
    assert result.num_columns == 0
    assert result.num_rows == 2
    assert result.schema.metadata == {b"\xff": b"\xfe"}


@pytest.mark.parametrize("record_batch", [False, True])
@pytest.mark.parametrize("location", ["schema", "field", "nested", "all"])
def test_user_metadata_cannot_impersonate_the_encoding_marker(
    record_batch: bool, location: str
) -> None:
    marker = b"calc-flow:pyarrow-metadata:hex-v1"
    prefixed = b"calc-flow-pyarrow-metadata-v1:61"
    metadata = {
        marker: b"1",
        b"owner": b"alice",
        prefixed: b"calc-flow-pyarrow-metadata-v1:62",
    }
    nested_metadata = metadata if location in {"nested", "all"} else None
    field_metadata = metadata if location in {"field", "all"} else None
    schema_metadata = metadata if location in {"schema", "all"} else None
    data_type = pa.struct([pa.field("nested", pa.int64(), metadata=nested_metadata)])
    schema = pa.schema(
        [pa.field("x", data_type, metadata=field_metadata)], metadata=schema_metadata
    )
    record = pa.RecordBatch.from_arrays(
        [pa.array([{"nested": 1}], type=data_type)], schema=schema
    )
    source = record if record_batch else pa.Table.from_batches([record])

    result = cf.Batch.from_pyarrow(source).to_pyarrow()
    assert result.schema.equals(schema, check_metadata=True)
    assert result.to_pydict() == {"x": [{"nested": 1}]}


def test_arrow_zero_column_rows_survive_roundtrip() -> None:
    record = pa.record_batch([[1, 2]], names=["x"]).select([])
    for source in (record, pa.Table.from_batches([record])):
        result = cf.Batch.from_pyarrow(source).to_pyarrow()
        assert result.num_columns == 0
        assert result.num_rows == 2


@pytest.mark.parametrize(
    "values, fill, expected",
    [
        ([9.0, 1.0, None, -0.0], -7, [1.0, -7.0, -0.0]),
        ([False, True, None, False], True, [True, True, False]),
    ],
)
def test_arrow_native_array_roundtrip(
    values: list[float | bool | None],
    fill: float | bool,
    expected: list[float | bool],
) -> None:
    source = pa.array(values).slice(1)
    native = cfa.from_arrow(source, shape=(1, 3))
    exported = native.to_arrow()
    assert exported.equals(source)
    result = native.to_numpy(fill_value=fill)
    np.testing.assert_array_equal(result, [expected])
    assert result.dtype == np.dtype(native.dtype)
    with pytest.raises(ValueError):
        result.setflags(write=True)
