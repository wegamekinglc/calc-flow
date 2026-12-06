from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from calc_flow import _native
from calc_flow._compat import dataclass
from calc_flow._macd import MacdOutputs, _macd_parameters

if TYPE_CHECKING:
    import numpy as np
    import pyarrow as pa

NativeArray = _native.NativeArray


def _integer(value: int, field: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise _native.ConfigError(f"{field}: must be nonnegative")
    return value


@dataclass(frozen=True, slots=True)
class ArrayExecutionOptions:
    """Per-call output element and allocation limits, excluding borrowed input."""

    max_elements: int = 10_000_000
    max_allocation_bytes: int = 256 * 1024 * 1024

    def __post_init__(self) -> None:
        _integer(self.max_elements, "max_elements")
        _integer(self.max_allocation_bytes, "max_allocation_bytes")


def asarray(values: object, *, copy: bool = False) -> NativeArray:
    """Borrow immutable array buffers or explicitly snapshot a NumPy ndarray.

    Zero-copy NumPy inputs are aligned native-endian float32/float64/int32 with
    rank up to two in C order and an immutable owner. Arrow inputs follow
    the producer's read-only buffer contract.
    """
    if type(copy) is not bool:
        raise TypeError("copy must be a bool")
    if copy:
        return _snapshot_numpy(values)
    if isinstance(values, NativeArray):
        return values

    import pyarrow as pa

    if isinstance(values, pa.Array):
        if values.type in (pa.float32(), pa.float64(), pa.int32()) and len(values):
            data = values.buffers()[1]
            if data.address % (values.type.bit_width // 8):
                raise BufferError("zero-copy Arrow import requires aligned values")
        return from_arrow(values)
    return _borrow_numpy(values)


def from_numpy(values: np.ndarray, *, copy: bool = True) -> NativeArray:
    """Snapshot a NumPy ndarray or borrow a compatible, immutable numeric view."""
    if type(copy) is not bool:
        raise TypeError("copy must be a bool")
    if copy:
        return _snapshot_numpy(values)
    return _borrow_numpy(values)


def _snapshot_numpy(values: object) -> NativeArray:
    import numpy as np

    if type(values) is not np.ndarray:
        raise TypeError("values must be an exact NumPy ndarray")
    if values.dtype not in (
        np.dtype("bool"),
        np.dtype("float32"),
        np.dtype("float64"),
        np.dtype("int32"),
    ):
        raise _native.ConfigError(
            "input.dtype: expected native-endian bool, float32, float64 or int32"
        )
    if values.ndim > 2:
        raise _native.ConfigError("input.shape: expected rank at most two")
    return _native._native_array_from_bytes(
        values.tobytes(order="C"), str(values.dtype), list(values.shape)
    )


def _numpy_view(values: object) -> np.ndarray:
    import numpy as np

    if type(values) is np.ndarray:
        return values
    if type(values) is memoryview:
        if not values.c_contiguous:
            raise BufferError("zero-copy import requires a C-contiguous buffer")
        return np.asarray(values)
    if isinstance(values, np.ma.MaskedArray):
        raise BufferError("masked input requires an Arrow validity bitmap")
    return _numpy_exporter_view(values)


def _numpy_exporter_view(values: object) -> np.ndarray:
    import numpy as np

    protocol = getattr(values, "__array_interface__", None)
    if protocol is None:
        raise TypeError("expected a native array, Arrow array or NumPy buffer")
    if protocol.get("mask") is not None:
        raise BufferError("masked input requires an Arrow validity bitmap")
    if protocol.get("strides") is not None:
        raise BufferError("zero-copy import requires a C-contiguous buffer")
    buffer = protocol.get("data")
    if type(buffer) not in (bytes, memoryview):
        raise BufferError("array interface must export an immutable buffer")
    # Use the buffer-protocol constructor so NumPy validates the extent. Do not
    # hand it an untrusted array interface containing a raw address.
    dtype = np.dtype(protocol["typestr"])
    if dtype not in (np.dtype("float32"), np.dtype("float64"), np.dtype("int32")):
        raise BufferError(
            "zero-copy NumPy import requires native-endian float32, float64 or int32"
        )
    return np.ndarray(
        protocol["shape"], dtype=dtype, buffer=buffer, offset=protocol.get("offset", 0)
    )


def _borrow_numpy(values: object) -> NativeArray:
    import numpy as np
    import pyarrow as pa

    view = _numpy_view(values)
    if view.dtype not in (np.dtype("float32"), np.dtype("float64"), np.dtype("int32")):
        raise BufferError(
            "zero-copy NumPy import requires native-endian float32, float64 or int32"
        )
    if view.ndim > 2 or not view.flags.c_contiguous or not view.flags.aligned:
        raise BufferError(
            "zero-copy NumPy import requires aligned C-contiguous rank 0–2"
        )
    start, end = _immutable_numpy_extent(view)
    buffer = pa.py_buffer(view)
    if view.size and not (
        start <= buffer.address and buffer.address + buffer.size <= end
    ):
        raise BufferError("NumPy view is outside its immutable owner's buffer")
    arrow = pa.Array.from_buffers(
        pa.from_numpy_dtype(view.dtype), view.size, [None, buffer]
    )
    return _native._native_array_from_arrow(arrow, list(view.shape))


def _immutable_numpy_extent(view: np.ndarray) -> tuple[int, int]:
    import numpy as np
    import pyarrow as pa

    root = view
    while type(root) in (np.ndarray, memoryview):
        if type(root) is np.ndarray:
            if root.flags.writeable:
                raise BufferError(
                    "writable NumPy storage requires an explicit snapshot"
                )
            root = root.base
        else:
            if not root.readonly:
                raise BufferError("writable buffer requires an explicit snapshot")
            root = root.obj
    if type(root) is bytes:
        buffer = pa.py_buffer(root)
        return buffer.address, buffer.address + buffer.size
    if isinstance(root, NativeArray):
        start, _ = root.__array_interface__["data"]
        return start, start + root.element_count * np.dtype(root.dtype).itemsize
    raise BufferError("zero-copy NumPy import requires a verifiable immutable owner")


def from_arrow(
    values: pa.Array, *, shape: tuple[int, ...] | None = None
) -> NativeArray:
    """Share a read-only Arrow float, Int32 or Boolean array with masks and offsets."""
    import pyarrow as pa

    if not isinstance(values, pa.Array):
        raise TypeError("values must be a PyArrow Array")
    dimensions = (len(values),) if shape is None else tuple(shape)
    for dimension in dimensions:
        _integer(dimension, "input.shape")
    return _native._native_array_from_arrow(values, list(dimensions))


def _execution(execution: ArrayExecutionOptions | None) -> ArrayExecutionOptions:
    if execution is None:
        return ArrayExecutionOptions()
    if not isinstance(execution, ArrayExecutionOptions):
        raise TypeError("execution must be ArrayExecutionOptions")
    return execution


def _reduce(
    array: NativeArray,
    operation: str,
    options: tuple[bool, int | None, bool],
    execution: ArrayExecutionOptions | None,
    *,
    ddof: int | None = None,
) -> NativeArray:
    skip_nulls, axis, keepdims = options
    if type(keepdims) is not bool:
        raise TypeError("keepdims must be a bool")
    if axis is not None:
        _integer(axis, "options.axis")
    if type(skip_nulls) is not bool:
        raise TypeError("skip_nulls must be a bool")
    limits = _execution(execution)
    return _native._native_array_reduce(
        array,
        operation,
        (skip_nulls, axis, keepdims),
        limits.max_elements,
        limits.max_allocation_bytes,
        ddof=ddof,
    )


def sum(
    array: NativeArray,
    *,
    skip_nulls: bool = True,
    axis: int | None = None,
    keepdims: bool = False,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return an exact Float64 sum, skipping nulls by default."""
    return _reduce(array, "sum", (skip_nulls, axis, keepdims), execution)


def mean(
    array: NativeArray,
    *,
    skip_nulls: bool = True,
    axis: int | None = None,
    keepdims: bool = False,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return an exact Float64 mean, skipping nulls by default."""
    return _reduce(array, "mean", (skip_nulls, axis, keepdims), execution)


def min(
    array: NativeArray,
    *,
    skip_nulls: bool = True,
    axis: int | None = None,
    keepdims: bool = False,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return the minimum in floating-point total order, skipping nulls by default."""
    return _reduce(array, "min", (skip_nulls, axis, keepdims), execution)


def max(
    array: NativeArray,
    *,
    skip_nulls: bool = True,
    axis: int | None = None,
    keepdims: bool = False,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return the maximum in floating-point total order, skipping nulls by default."""
    return _reduce(array, "max", (skip_nulls, axis, keepdims), execution)


def _ddof(value: int) -> int:
    _integer(value, "options.ddof")
    if value > 1:
        raise _native.ConfigError("options.ddof: expected 0 or 1")
    return value


def var(  # noqa: PLR0913
    array: NativeArray,
    *,
    axis: int | None = None,
    keepdims: bool = False,
    skip_nulls: bool = True,
    ddof: Literal[0, 1] = 1,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return Float64 variance, skipping nulls by default."""
    return _reduce(
        array, "var", (skip_nulls, axis, keepdims), execution, ddof=_ddof(ddof)
    )


def std(  # noqa: PLR0913
    array: NativeArray,
    *,
    axis: int | None = None,
    keepdims: bool = False,
    skip_nulls: bool = True,
    ddof: Literal[0, 1] = 1,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return Float64 standard deviation, skipping nulls by default."""
    return _reduce(
        array, "std", (skip_nulls, axis, keepdims), execution, ddof=_ddof(ddof)
    )


def ewma(
    array: NativeArray,
    *,
    span: int,
    min_periods: int = 1,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return float64 EWMA with the native table missing-value/warmup contract."""
    limits = _execution(execution)
    return _native._native_array_ewma(
        array,
        _integer(span, "options.span"),
        _integer(min_periods, "options.min_periods"),
        limits.max_elements,
        limits.max_allocation_bytes,
    )


def rolling_mean(
    array: NativeArray,
    *,
    window: int,
    min_periods: int = 1,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return aligned float64 row-window means with compensated sliding sums."""
    limits = _execution(execution)
    return _native._native_array_rolling_mean(
        array,
        _integer(window, "options.window"),
        _integer(min_periods, "options.min_periods"),
        limits.max_elements,
        limits.max_allocation_bytes,
    )


def rolling_std(
    array: NativeArray,
    *,
    window: int,
    min_periods: int = 1,
    ddof: Literal[0, 1] = 1,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return aligned float64 row-window standard deviations."""
    limits = _execution(execution)
    return _native._native_array_rolling_std(
        array,
        _integer(window, "options.window"),
        _integer(min_periods, "options.min_periods"),
        _ddof(ddof),
        limits.max_elements,
        limits.max_allocation_bytes,
    )


def _indicator_period(period: int) -> int:
    if type(period) is not int:
        raise TypeError("options.period must be an integer")
    if not 1 <= period <= 2**64 - 1:
        raise _native.ConfigError("options.period: must be a positive u64")
    return period


def _indicator_owner(array: NativeArray, name: str) -> None:
    if not isinstance(array, NativeArray):
        raise TypeError(f"{name} must be a NativeArray")


def rsi(
    array: NativeArray,
    *,
    period: int,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return aligned Wilder RSI; missing prices reset its warm-up segment."""
    count = _indicator_period(period)
    _indicator_owner(array, "array")
    limits = _execution(execution)
    return _native._native_array_rsi(
        array, count, limits.max_elements, limits.max_allocation_bytes
    )


def atr(
    high: NativeArray,
    low: NativeArray,
    close: NativeArray,
    *,
    period: int,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return aligned Wilder ATR for equal-length floating high/low/close vectors."""
    count = _indicator_period(period)
    _indicator_owner(high, "high")
    _indicator_owner(low, "low")
    _indicator_owner(close, "close")
    limits = _execution(execution)
    return _native._native_array_atr(
        high, low, close, count, limits.max_elements, limits.max_allocation_bytes
    )


# The versioned public API exposes five named MACD parameters plus execution.
def macd_components(  # noqa: PLR0913
    array: NativeArray,
    *,
    fast_span: int = 12,
    slow_span: int = 26,
    signal_span: int = 9,
    min_periods: int = 1,
    signal_min_periods: int = 1,
    execution: ArrayExecutionOptions | None = None,
) -> MacdOutputs[NativeArray]:
    """Return three aligned native arrays from one composed EWMA state."""
    try:
        options = _macd_parameters(
            (fast_span, slow_span, signal_span, min_periods, signal_min_periods),
            "options",
        )
    except ValueError as error:
        raise _native.ConfigError(str(error)) from error
    _indicator_owner(array, "array")
    limits = _execution(execution)
    return MacdOutputs(
        *_native._native_array_macd_components(
            array, options, limits.max_elements, limits.max_allocation_bytes
        )
    )


def _unary(
    array: NativeArray, operation: str, execution: ArrayExecutionOptions | None
) -> NativeArray:
    limits = _execution(execution)
    return _native._native_array_unary(
        array, operation, limits.max_elements, limits.max_allocation_bytes
    )


def _binary(
    left: NativeArray,
    right: NativeArray,
    operation: str,
    execution: ArrayExecutionOptions | None,
) -> NativeArray:
    limits = _execution(execution)
    return _native._native_array_binary(
        left, right, operation, limits.max_elements, limits.max_allocation_bytes
    )


def neg(
    array: NativeArray, *, execution: ArrayExecutionOptions | None = None
) -> NativeArray:
    """Negate floating values."""
    return _unary(array, "neg", execution)


def abs(
    array: NativeArray, *, execution: ArrayExecutionOptions | None = None
) -> NativeArray:
    """Return floating absolute values."""
    return _unary(array, "abs", execution)


def sqrt(
    array: NativeArray, *, execution: ArrayExecutionOptions | None = None
) -> NativeArray:
    """Return Float64 IEEE square roots of floating values."""
    return _unary(array, "sqrt", execution)


def log(
    array: NativeArray, *, execution: ArrayExecutionOptions | None = None
) -> NativeArray:
    """Return Float64 IEEE natural logarithms of floating values."""
    return _unary(array, "log", execution)


def exp(
    array: NativeArray, *, execution: ArrayExecutionOptions | None = None
) -> NativeArray:
    """Return Float64 IEEE exponentials of floating values."""
    return _unary(array, "exp", execution)


def logical_not(
    array: NativeArray, *, execution: ArrayExecutionOptions | None = None
) -> NativeArray:
    """Negate Boolean values, preserving nulls."""
    return _unary(array, "logical_not", execution)


def add(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Add floating operands."""
    return _binary(left, right, "add", execution)


def subtract(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Subtract floating operands."""
    return _binary(left, right, "subtract", execution)


def multiply(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Multiply floating operands."""
    return _binary(left, right, "multiply", execution)


def divide(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Divide floating operands using IEEE rules."""
    return _binary(left, right, "divide", execution)


def pow(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Raise values to a finite scalar exponent with magnitude at most 64."""
    return _binary(left, right, "pow", execution)


def equal(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Test equality for floats or operands that are both Boolean or both Int32."""
    return _binary(left, right, "equal", execution)


def not_equal(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Test inequality for floats or operands that are both Boolean or both Int32."""
    return _binary(left, right, "not_equal", execution)


def less(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Apply less-than to floats or a pair of Int32 operands."""
    return _binary(left, right, "less", execution)


def less_equal(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Apply less-than-or-equal to floats or a pair of Int32 operands."""
    return _binary(left, right, "less_equal", execution)


def greater(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Apply greater-than to floats or a pair of Int32 operands."""
    return _binary(left, right, "greater", execution)


def greater_equal(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Apply greater-than-or-equal to floats or a pair of Int32 operands."""
    return _binary(left, right, "greater_equal", execution)


def logical_and(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return Kleene Boolean AND."""
    return _binary(left, right, "logical_and", execution)


def logical_or(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return Kleene Boolean OR."""
    return _binary(left, right, "logical_or", execution)


def logical_xor(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return null-propagating Boolean XOR."""
    return _binary(left, right, "logical_xor", execution)


def where(
    condition: NativeArray,
    if_true: NativeArray,
    if_false: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Select a branch by Boolean condition, as in ``calc_flow.row.where``.

    False and null conditions select ``if_false``. A null in the selected
    branch produces null. An Int32 branch requires an Int32 peer.
    """
    limits = _execution(execution)
    return _native._native_array_where(
        condition, if_true, if_false, limits.max_elements, limits.max_allocation_bytes
    )


where_ = where


def matmul(
    left: NativeArray,
    right: NativeArray,
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Multiply rank-2 non-null floating arrays in deterministic inner order."""
    limits = _execution(execution)
    return _native._native_array_matmul(
        left, right, limits.max_elements, limits.max_allocation_bytes
    )


def reshape(
    array: NativeArray,
    shape: Sequence[int],
    *,
    execution: ArrayExecutionOptions | None = None,
) -> NativeArray:
    """Return an owned packed shape alias, charging only the new descriptor."""
    dimensions = tuple(shape)
    for dimension in dimensions:
        _integer(dimension, "input.shape")
    limits = _execution(execution)
    return _native._native_array_reshape(
        array, list(dimensions), limits.max_elements, limits.max_allocation_bytes
    )


def transpose(
    array: NativeArray, *, execution: ArrayExecutionOptions | None = None
) -> NativeArray:
    """Swap matrix axes into packed row order; scalars and vectors are aliases."""
    limits = _execution(execution)
    return _native._native_array_transpose(
        array, limits.max_elements, limits.max_allocation_bytes
    )
