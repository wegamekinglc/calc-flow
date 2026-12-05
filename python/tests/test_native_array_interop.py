from __future__ import annotations

import gc
import weakref

import numpy as np
import pyarrow as pa
import pytest

import calc_flow.array as cfa


@pytest.mark.parametrize(
    ("dtype", "shape"),
    [("float32", (2, 2)), ("float64", (4,)), ("float64", ()), ("float32", (2, 0))],
)
def test_numpy_borrow_shares_native_storage(dtype: str, shape: tuple[int, ...]) -> None:
    count = int(np.prod(shape))
    payload = np.array([9.0, 1.0, -0.0, np.nan, 4.0], dtype=dtype).tobytes()
    source = np.frombuffer(
        payload, dtype=dtype, count=count, offset=np.dtype(dtype).itemsize
    )
    source = source.reshape(shape)
    owner = cfa.asarray(source, copy=False)
    result = owner.to_numpy(copy=False)
    assert result.shape == source.shape
    assert result.dtype == source.dtype
    assert cfa.asarray(owner) is owner
    if count:
        assert np.shares_memory(result, source)
        assert owner.to_arrow().buffers()[1].address == source.ctypes.data
        bits = np.dtype(f"u{source.itemsize}")
        np.testing.assert_array_equal(result.view(bits), source.view(bits))
    with pytest.raises(ValueError):
        result.setflags(write=True)


def test_numpy_protocol_keeps_imported_values_alive() -> None:
    source = np.frombuffer(np.arange(6, dtype="float64").tobytes(), dtype="float64")
    pointer = source.ctypes.data
    witness = weakref.ref(source)
    owner = cfa.from_numpy(source, copy=False)
    result = np.asarray(owner)
    if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
        assert np.asarray(owner, copy=False).ctypes.data == pointer
        with pytest.raises(ValueError, match="copy"):
            np.asarray(owner, dtype="float32", copy=False)
    del source, owner
    gc.collect()
    assert witness() is not None
    assert result.ctypes.data == pointer
    assert result.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    with pytest.raises(ValueError):
        result.setflags(write=True)
    del result
    gc.collect()
    assert witness() is None


def test_numpy_borrow_accepts_a_view_of_engine_owned_values() -> None:
    native = cfa.neg(cfa.from_arrow(pa.array([-1.0, -2.0, -3.0])))
    source = native.to_numpy(copy=False)[1:]
    rebound = cfa.asarray(source)
    result = rebound.to_numpy(copy=False)
    assert result.ctypes.data == source.ctypes.data
    assert result.tolist() == [2.0, 3.0]


def test_numpy_borrow_requires_an_immutable_compatible_owner() -> None:
    mutable = np.arange(8, dtype="float64")
    read_only_view = mutable.view()
    read_only_view.setflags(write=False)
    reversible = mutable.copy()
    reversible.setflags(write=False)
    raw = mutable.tobytes()
    immutable = np.frombuffer(raw, dtype="float64")
    for incompatible in (
        mutable,
        read_only_view,
        reversible,
        immutable[::-1],
        immutable[::2],
        immutable.reshape(2, 4).T,
        immutable.reshape(2, 2, 2),
        np.frombuffer(raw, dtype=immutable.dtype.newbyteorder("S")),
        np.frombuffer(b"x" + raw, offset=1, dtype="float64"),
        np.frombuffer(b"\x00\x01", dtype="bool"),
        np.ma.array(
            immutable, mask=[False, True, False, False, False, False, False, False]
        ),
    ):
        with pytest.raises(BufferError):
            cfa.asarray(incompatible, copy=False)
    result = cfa.asarray(mutable, copy=True).to_numpy()
    mutable[:] = 99.0
    assert result[0] == 0.0


def test_numpy_consumer_cannot_silently_drop_arrow_nulls_or_unpack_bool() -> None:
    nullable = cfa.from_arrow(pa.array([1.0, None]))
    boolean = cfa.from_arrow(pa.array([True, False]))
    for owner in (nullable, boolean):
        with pytest.raises(BufferError):
            owner.to_numpy(copy=False)
        with pytest.raises(BufferError):
            np.asarray(owner)
    with pytest.raises(ValueError, match="fill_value"):
        nullable.to_numpy(copy=False, fill_value=0.0)
    assert nullable.to_numpy(fill_value=0.0).tolist() == [1.0, 0.0]


def test_arrow_asarray_refuses_an_unaligned_foreign_buffer() -> None:
    raw = b"x" + np.arange(3, dtype="float64").tobytes()
    arrow = pa.Array.from_buffers(pa.float64(), 3, [None, pa.py_buffer(raw).slice(1)])
    with pytest.raises(BufferError, match="align"):
        cfa.asarray(arrow, copy=False)
    assert cfa.from_arrow(arrow).to_numpy().tolist() == [0.0, 1.0, 2.0]


def test_python_buffer_sources_share_the_original_payload() -> None:
    source = np.frombuffer(np.arange(4, dtype="float64").tobytes(), dtype="float64")

    class Exporter:
        __array_interface__ = {
            "version": 3,
            "shape": (2,),
            "typestr": source.dtype.str,
            "data": source.base,
            "offset": source.itemsize,
        }

    result = cfa.asarray(Exporter(), copy=False).to_numpy(copy=False)
    assert result.ctypes.data == source[1:].ctypes.data
    assert result.tolist() == [1.0, 2.0]
    readonly_buffer = memoryview(source)[1:3]
    result = cfa.asarray(readonly_buffer, copy=False).to_numpy(copy=False)
    assert result.ctypes.data == source[1:].ctypes.data


def test_python_array_interface_does_not_read_an_unverified_address() -> None:
    class RawPointer:
        __array_interface__ = {
            "version": 3,
            "shape": (1,),
            "typestr": np.dtype("float64").str,
            "data": (8, True),
        }

    class IncompatibleFormat:
        __array_interface__ = {
            "version": 3,
            "shape": (1,),
            "typestr": "|O",
            "data": b"not a pointer",
        }

    for values in (RawPointer(), IncompatibleFormat()):
        with pytest.raises(BufferError):
            cfa.asarray(values, copy=False)


def test_copy_flags_require_actual_booleans_and_snapshot_keeps_mask_contract() -> None:
    raw = np.array([1.0, 2.0])
    with pytest.raises(TypeError, match="copy"):
        cfa.asarray(raw, copy=0)
    with pytest.raises(TypeError, match="copy"):
        cfa.from_numpy(raw, copy=0)
    with pytest.raises(TypeError, match="ndarray"):
        cfa.asarray(np.ma.array(raw, mask=[False, True]), copy=True)
