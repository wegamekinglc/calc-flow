from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pyarrow as pa

_MARKER = b"calc-flow:pyarrow-metadata:hex-v1"
_PREFIX = b"calc-flow-pyarrow-metadata-v1:"


def _encode_metadata(metadata: dict[bytes, bytes] | None) -> dict[bytes, bytes] | None:
    if metadata is None:
        return None
    return {
        _PREFIX + key.hex().encode("ascii"): _PREFIX + value.hex().encode("ascii")
        for key, value in metadata.items()
    }


def _decode_metadata(metadata: dict[bytes, bytes] | None) -> dict[bytes, bytes] | None:
    if metadata is None:
        return None
    decoded = {}
    for key, value in metadata.items():
        if key == _MARKER:
            continue
        if key.startswith(_PREFIX) and value.startswith(_PREFIX):
            key = bytes.fromhex(key[len(_PREFIX) :].decode("ascii"))
            value = bytes.fromhex(value[len(_PREFIX) :].decode("ascii"))
        decoded[key] = value
    return decoded


def _transform_field(
    field: pa.Field,
    metadata_transform: Callable[
        [dict[bytes, bytes] | None], dict[bytes, bytes] | None
    ],
) -> pa.Field:
    return pa.field(
        field.name,
        _transform_type(field.type, metadata_transform),
        nullable=field.nullable,
        metadata=metadata_transform(field.metadata),
    )


def _transform_list_view_type(
    data_type: pa.DataType,
    metadata_transform: Callable[
        [dict[bytes, bytes] | None], dict[bytes, bytes] | None
    ],
) -> pa.DataType | None:
    if getattr(pa.types, "is_list_view", lambda _: False)(data_type):
        return pa.list_view(_transform_field(data_type.value_field, metadata_transform))
    if getattr(pa.types, "is_large_list_view", lambda _: False)(data_type):
        return pa.large_list_view(
            _transform_field(data_type.value_field, metadata_transform)
        )
    return None


def _transform_nested_type(
    data_type: pa.DataType,
    metadata_transform: Callable[
        [dict[bytes, bytes] | None], dict[bytes, bytes] | None
    ],
) -> pa.DataType | None:
    def field(value: pa.Field) -> pa.Field:
        return _transform_field(value, metadata_transform)

    if pa.types.is_struct(data_type):
        return pa.struct([field(value) for value in data_type])
    if pa.types.is_list(data_type):
        return pa.list_(field(data_type.value_field))
    if pa.types.is_large_list(data_type):
        return pa.large_list(field(data_type.value_field))
    if pa.types.is_fixed_size_list(data_type):
        return pa.list_(field(data_type.value_field), data_type.list_size)
    if pa.types.is_map(data_type):
        return pa.map_(
            field(data_type.key_field),
            field(data_type.item_field),
            keys_sorted=getattr(
                data_type,
                "keys_sorted",
                str(data_type).endswith(", keys_sorted>"),
            ),
        )
    return _transform_list_view_type(data_type, metadata_transform)


def _transform_type(
    data_type: pa.DataType,
    metadata_transform: Callable[
        [dict[bytes, bytes] | None], dict[bytes, bytes] | None
    ],
) -> pa.DataType:
    nested = _transform_nested_type(data_type, metadata_transform)
    if nested is not None:
        return nested
    if pa.types.is_dictionary(data_type):
        return pa.dictionary(
            data_type.index_type,
            _transform_type(data_type.value_type, metadata_transform),
            ordered=data_type.ordered,
        )
    if pa.types.is_union(data_type):
        return pa.union(
            [_transform_field(value, metadata_transform) for value in data_type],
            mode=data_type.mode,
            type_codes=list(data_type.type_codes),
        )
    if getattr(pa.types, "is_run_end_encoded", lambda _: False)(data_type):
        return pa.run_end_encoded(
            data_type.run_end_type,
            _transform_type(data_type.value_type, metadata_transform),
        )
    if isinstance(data_type, pa.ExtensionType):
        storage = _transform_type(data_type.storage_type, metadata_transform)
        return data_type.__arrow_ext_deserialize__(
            storage, data_type.__arrow_ext_serialize__()
        )
    return data_type


def _transform_schema(
    schema: pa.Schema,
    metadata_transform: Callable[
        [dict[bytes, bytes] | None], dict[bytes, bytes] | None
    ],
) -> pa.Schema:
    return pa.schema(
        [_transform_field(field, metadata_transform) for field in schema],
        metadata=metadata_transform(schema.metadata),
    )


def _encode_schema(schema: pa.Schema) -> pa.Schema:
    encoded = _transform_schema(schema, _encode_metadata)
    metadata = dict(encoded.metadata or {})
    metadata[_MARKER] = b"1"
    return encoded.with_metadata(metadata)


def _decode_schema(schema: pa.Schema) -> pa.Schema:
    if schema.metadata is None or schema.metadata.get(_MARKER) != b"1":
        return schema
    return _transform_schema(schema, _decode_metadata)


def _zero_column_batch(rows: int, schema: pa.Schema) -> pa.RecordBatch:
    return (
        pa.RecordBatch.from_arrays([pa.nulls(rows)], names=["placeholder"])
        .select([])
        .replace_schema_metadata(schema.metadata)
    )


def _retype_array(value: pa.Array, data_type: pa.DataType) -> pa.Array:
    if isinstance(data_type, pa.ExtensionType):
        storage = value.storage if isinstance(value, pa.ExtensionArray) else value
        storage = _retype_array(storage, data_type.storage_type)
        return pa.ExtensionArray.from_storage(data_type, storage)
    return value.cast(data_type)


def _with_schema(value: Any, schema: pa.Schema) -> Any:
    if value.num_columns == 0 and value.num_rows:
        if isinstance(value, pa.RecordBatch):
            return _zero_column_batch(value.num_rows, schema)
        return pa.Table.from_batches(
            [
                _zero_column_batch(batch.num_rows, schema)
                for batch in value.to_batches()
            ],
            schema=schema,
        )
    if isinstance(value, pa.RecordBatch):
        return pa.RecordBatch.from_arrays(
            [
                _retype_array(array, field.type)
                for array, field in zip(value.columns, schema)
            ],
            schema=schema,
        )
    return pa.Table.from_arrays(
        [
            pa.chunked_array(
                [_retype_array(chunk, field.type) for chunk in column.chunks],
                type=field.type,
            )
            for column, field in zip(value.columns, schema)
        ],
        schema=schema,
    )


def _encode_arrow_value(value: Any) -> Any:
    if isinstance(value, pa.RecordBatchReader):
        value = value.read_all()
    elif not isinstance(value, (pa.Table, pa.RecordBatch)):
        value = pa.table(value)
    return _with_schema(value, _encode_schema(value.schema))


def _decode_arrow_value(value: Any) -> Any:
    return _with_schema(value, _decode_schema(value.schema))


def _decode_arrow_schema(schema: pa.Schema) -> pa.Schema:
    return _decode_schema(schema)
