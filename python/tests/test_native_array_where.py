from __future__ import annotations

import ctypes
import mmap
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import calc_flow.array as cfa


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux mincore")
@pytest.mark.parametrize(
    "scalar_on_true", [False, True], ids=["scalar-false", "scalar-true"]
)
@pytest.mark.parametrize(
    "mapped_scalar", [False, True], ids=["mapped-vector", "mapped-scalar"]
)
def test_where_keeps_unselected_mapping_nonresident(
    tmp_path: Path, scalar_on_true: bool, mapped_scalar: bool
) -> None:
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    mincore.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_ubyte),
    ]
    mincore.restype = ctypes.c_int

    size = 2 << 20
    rows = size // np.dtype(np.float64).itemsize
    mapped_rows = 1 if mapped_scalar else rows
    mapped_size = mmap.PAGESIZE if mapped_scalar else size
    with (tmp_path / "branch").open("w+b") as backing:
        backing.truncate(mapped_size)
        mapping = mmap.mmap(backing.fileno(), mapped_size, access=mmap.ACCESS_READ)
    mapping.madvise(mmap.MADV_RANDOM)
    buffer = pa.py_buffer(mapping)
    arrow = pa.Array.from_buffers(pa.float64(), mapped_rows, [None, buffer])
    mapped = cfa.from_arrow(arrow, shape=() if mapped_scalar else (rows,))
    assert mapped.to_arrow().buffers()[1].address == buffer.address

    def resident_pages() -> int:
        status = (ctypes.c_ubyte * (mapped_size // mmap.PAGESIZE))()
        assert mincore(buffer.address, mapped_size, status) == 0, ctypes.get_errno()
        return sum(page & 1 for page in status)

    sample = cfa.from_numpy(
        np.full(rows if mapped_scalar else (), 7.0, dtype=np.float64)
    )
    scalar, vector = (mapped, sample) if mapped_scalar else (sample, mapped)
    branches = (scalar, vector) if scalar_on_true else (vector, scalar)
    mapped_on_true = scalar_on_true == mapped_scalar
    condition = cfa.from_arrow(
        pa.array(np.full(rows, not mapped_on_true, dtype=np.bool_))
    )
    assert resident_pages() == 0
    result = cfa.where_(condition, *branches)
    unselected_resident = resident_pages()
    np.testing.assert_array_equal(result.to_numpy(), np.full(rows, 7.0))
    assert unselected_resident == 0

    select_mapped = cfa.from_arrow(
        pa.array(np.full(rows, mapped_on_true, dtype=np.bool_))
    )
    selected = cfa.where_(select_mapped, *branches)
    assert resident_pages() == mapped_size // mmap.PAGESIZE
    np.testing.assert_array_equal(selected.to_numpy(), np.zeros(rows))
