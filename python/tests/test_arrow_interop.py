from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

import calc_flow as cf
import calc_flow.array as cfa

_METADATA = {b"\xff": b"\xfe"}
_NESTED_FIELD = pa.field("nested", pa.int64(), metadata=_METADATA)
_NON_UTF8_NESTED_TYPES = [
    pa.map_(
        pa.field("key", pa.string(), nullable=False, metadata=_METADATA),
        pa.field("value", pa.int64(), metadata=_METADATA),
    ),
    pa.map_(
        pa.field("key", pa.string(), nullable=False, metadata=_METADATA),
        pa.field("value", pa.int64(), metadata=_METADATA),
        keys_sorted=True,
    ),
    pa.dictionary(pa.int8(), pa.struct([_NESTED_FIELD])),
    pa.union(
        [pa.field("a", pa.int64(), metadata=_METADATA)],
        mode="sparse",
        type_codes=[7],
    ),
    pa.list_(_NESTED_FIELD),
    pa.list_(_NESTED_FIELD, 2),
    pa.large_list(_NESTED_FIELD),
]
if hasattr(pa, "run_end_encoded"):
    _NON_UTF8_NESTED_TYPES.append(
        pa.run_end_encoded(pa.int16(), pa.struct([_NESTED_FIELD]))
    )
if hasattr(pa, "list_view"):
    _NON_UTF8_NESTED_TYPES.append(pa.list_view(_NESTED_FIELD))
if hasattr(pa, "large_list_view"):
    _NON_UTF8_NESTED_TYPES.append(pa.large_list_view(_NESTED_FIELD))


class _NestedMetadataExtension(pa.ExtensionType):
    def __init__(self, storage_type: pa.DataType | None = None):
        super().__init__(
            storage_type or pa.struct([_NESTED_FIELD]),
            "calc_flow.test.nested_metadata_extension",
        )

    def __arrow_ext_serialize__(self) -> bytes:
        return b"nested-metadata"

    @classmethod
    def __arrow_ext_deserialize__(
        cls, storage_type: pa.DataType, serialized: bytes
    ) -> _NestedMetadataExtension:
        return cls(storage_type)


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


@pytest.mark.parametrize("data_type", _NON_UTF8_NESTED_TYPES)
def test_non_utf8_metadata_schema_transforms_nested_layouts(
    data_type: pa.DataType,
) -> None:
    from calc_flow._arrow_metadata import _decode_schema, _encode_schema

    schema = pa.schema(
        [pa.field("x", data_type, metadata=_METADATA)], metadata=_METADATA
    )
    decoded = _decode_schema(_encode_schema(schema))
    assert decoded.equals(schema, check_metadata=True)


def test_metadata_decoder_preserves_plain_schema_and_unencoded_entries() -> None:
    from calc_flow._arrow_metadata import _decode_schema, _encode_schema

    plain = pa.schema([pa.field("x", pa.int64())])
    assert _decode_schema(plain) is plain

    schema = pa.schema([pa.field("x", pa.int64())], metadata=_METADATA)
    encoded = _encode_schema(schema)
    enriched = encoded.with_metadata({**encoded.metadata, b"owner": b"alice"})
    decoded = _decode_schema(enriched)
    assert decoded.metadata[b"owner"] == b"alice"
    assert decoded.metadata[b"\xff"] == b"\xfe"


def test_metadata_helpers_accept_reader_stream_and_schema_exports() -> None:
    from calc_flow._arrow_metadata import (
        _decode_arrow_schema,
        _decode_arrow_value,
        _encode_arrow_value,
    )

    schema = pa.schema([pa.field("x", pa.int64())], metadata=_METADATA)
    record = pa.RecordBatch.from_arrays([pa.array([1])], schema=schema)
    table = pa.Table.from_batches([record])
    reader = pa.RecordBatchReader.from_batches(schema, [record])
    encoded = _encode_arrow_value(reader)
    assert _decode_arrow_value(encoded).schema.equals(schema, check_metadata=True)
    assert _decode_arrow_schema(encoded.schema).equals(schema, check_metadata=True)

    if hasattr(table, "__arrow_c_stream__"):

        class Stream:
            def __arrow_c_stream__(self, _requested_schema=None):
                return table.__arrow_c_stream__()

        streamed = _encode_arrow_value(Stream())
        assert _decode_arrow_value(streamed).schema.equals(schema, check_metadata=True)


@pytest.mark.skipif(
    not hasattr(pa.Table, "__arrow_c_stream__"), reason="requires Arrow capsules"
)
def test_one_shot_arrow_stream_with_non_utf8_metadata_is_exported_once() -> None:
    schema = pa.schema([("x", pa.int64())], metadata=_METADATA)
    table = pa.table({"x": [1, 2]}, schema=schema)

    class OneShot:
        def __init__(self, source: pa.Table):
            self.source = source
            self.calls = 0

        def __arrow_c_stream__(self, _requested_schema=None):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("stream already exported")
            return self.source.__arrow_c_stream__()

    stream = OneShot(table)
    result = cf.Batch.from_pyarrow(stream).to_pyarrow()
    assert stream.calls == 1
    assert result.schema.equals(schema, check_metadata=True)
    assert result.to_pydict() == {"x": [1, 2]}


def test_extension_storage_nested_non_utf8_metadata_roundtrips() -> None:
    extension = _NestedMetadataExtension()
    pa.register_extension_type(extension)
    try:
        storage = pa.array([{"nested": 1}, {"nested": 2}], type=extension.storage_type)
        array = pa.ExtensionArray.from_storage(extension, storage)
        table = pa.Table.from_arrays([array], names=["ext"])

        result = cf.Batch.from_pyarrow(table).to_pyarrow()
        result_type = result["ext"].type
        assert result_type.extension_name == extension.extension_name
        assert result_type.__arrow_ext_serialize__() == b"nested-metadata"
        assert result_type.storage_type == extension.storage_type
        assert result_type.storage_type[0].metadata == _METADATA
        chunk = result["ext"].chunk(0)
        assert chunk.type.storage_type[0].metadata == _METADATA
        assert result.to_pydict() == {"ext": [{"nested": 1}, {"nested": 2}]}
    finally:
        pa.unregister_extension_type(extension.extension_name)


def test_list_nested_extension_roundtrip_preserves_values_and_schema_metadata() -> None:
    extension = _NestedMetadataExtension()
    pa.register_extension_type(extension)
    try:
        storage = pa.array([{"nested": 1}, {"nested": 2}], type=extension.storage_type)
        array = pa.ExtensionArray.from_storage(extension, storage)
        offsets = pa.array([0, 2], type=pa.int32())
        values = pa.ListArray.from_arrays(offsets, array)
        table = pa.Table.from_arrays([values], names=["ext"])

        result = cf.Batch.from_pyarrow(table).to_pyarrow()
        result_type = result.schema[0].type.value_type
        assert result_type.extension_name == extension.extension_name
        assert result_type.storage_type[0].metadata == _METADATA
        assert result.to_pydict() == {"ext": [[{"nested": 1}, {"nested": 2}]]}
    finally:
        pa.unregister_extension_type(extension.extension_name)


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
