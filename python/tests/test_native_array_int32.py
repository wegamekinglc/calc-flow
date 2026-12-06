from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from calc_flow import ConfigError
from calc_flow import array as a


def test_int32_borrow_and_compare_keep_four_byte_values() -> None:
    data = np.array([0, np.iinfo("int32").max, -5, np.iinfo("int32").min])
    source = np.frombuffer(data.astype("int32").tobytes(), dtype="int32")
    values = a.asarray(source, copy=False)
    assert values.dtype == "int32"
    view = values.to_numpy(copy=False)
    assert values.estimated_bytes == source.nbytes + np.dtype(np.uintp).itemsize
    assert view.ctypes.data == source.ctypes.data
    assert np.shares_memory(view, source) and not view.flags.writeable
    with pytest.raises(ValueError):
        view.setflags(write=True)
    zero = a.from_numpy(np.array(0, dtype="int32"))
    clipped = a.where_(a.greater_equal(values, zero), values, zero)
    assert clipped.dtype == "int32"
    np.testing.assert_array_equal(clipped.to_numpy(copy=False), np.maximum(source, 0))
    with pytest.raises(ConfigError, match="floating-point"):
        a.add(values, zero)


def test_int32_sliced_arrow_roundtrip_preserves_bitmap_and_values() -> None:
    source = pa.array([5, None, -12, 27, None], type=pa.int32()).slice(1, 4)
    reshaped = a.reshape(a.asarray(source, copy=False), (2, 2))
    roundtrip = reshaped.to_arrow()
    assert roundtrip.equals(source) and roundtrip.type == pa.int32()
    assert roundtrip.offset == source.offset
    assert tuple(buffer.address for buffer in roundtrip.buffers()) == tuple(
        buffer.address for buffer in source.buffers()
    )
    result = reshaped.to_numpy(fill_value=np.iinfo("int32").min)
    assert result.dtype == np.int32
    assert result.tolist() == [[-2147483648, -12], [27, -2147483648]]
    with pytest.raises(OverflowError):
        reshaped.to_numpy(fill_value=2**31)
    with pytest.raises(TypeError):
        reshaped.to_numpy(fill_value=1.25)
