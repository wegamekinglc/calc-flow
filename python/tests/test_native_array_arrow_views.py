from __future__ import annotations

import pyarrow as pa
import pytest

from calc_flow import Batch, array


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64(), pa.int32(), pa.bool_()])
def test_nullable_arrow_views_share_original_buffers(dtype: pa.DataType) -> None:
    tail = [False, None, True, False] if dtype == pa.bool_() else [1, None, 3, 4]
    source = pa.array([None] * 11 + tail, type=dtype).slice(11)
    addresses = [buffer.address for buffer in source.buffers()]
    native = array.from_arrow(source)
    reshaped = array.reshape(native, (1, 4))

    batch = Batch.from_array(reshaped, backend="native")
    alias = batch.array
    assert alias.shape == (1, 4)
    transposed = array.transpose(alias)
    assert transposed.shape == (4, 1)

    for view in (native, reshaped, alias, array.transpose(native), transposed):
        exported = view.to_arrow()
        assert exported.offset == 11
        assert [buffer.address for buffer in exported.buffers()] == addresses
        assert exported.equals(source)

    del source, native, reshaped, batch, alias, exported, view
    exported = transposed.to_arrow()
    assert exported.to_pylist() == tail
    assert exported.offset == 11
    assert [buffer.address for buffer in exported.buffers()] == addresses


def test_nullable_arrow_materializing_transpose_reorders_values_and_mask() -> None:
    source = pa.array([None] * 11 + [1.0, None, 3.0, 4.0, 5.0, 6.0]).slice(11)
    native = array.from_arrow(source, shape=(2, 3))

    transposed = array.transpose(native)

    assert transposed.shape == (3, 2)
    exported = transposed.to_arrow()
    assert exported.to_pylist() == [1.0, 4.0, None, 5.0, 3.0, 6.0]
    validity, values = exported.buffers()
    assert validity.address != source.buffers()[0].address
    assert values.address != source.buffers()[1].address


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64(), pa.int32()])
def test_all_valid_arrow_slice_shares_payload(dtype: pa.DataType) -> None:
    values = pa.array(range(15), type=dtype).buffers()[1]
    bitmap = pa.py_buffer(b"\xff\xff")
    source = pa.Array.from_buffers(dtype, 4, [bitmap, values], null_count=-1, offset=11)

    exported = array.from_arrow(source).to_arrow()

    width = dtype.bit_width // 8
    assert exported.equals(source)
    assert exported.null_count == 0
    # Arrow may omit an all-valid bitmap. The logical values must still share storage.
    assert (
        exported.buffers()[1].address + exported.offset * width
        == values.address + source.offset * width
    )
