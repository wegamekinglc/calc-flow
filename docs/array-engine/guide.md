# Arrays and matrices

[Engine index](README.md)

Calc Flow supports native arrays and explicit NumPy and JAX array providers
alongside Arrow table calculations. The native `calc_flow.array.NativeArray`
and registered `native:array_expr@1` provider require neither NumPy nor JAX;
see the [Python array API](python-api.md#native-arrays) for supported types
and the [operator reference](operators.md) for operations and execution paths.
Compose table-attached matrix expressions with the root `cf.linalg`,
`cf.parameter`, and `cf.table` namespaces. For NumPy/JAX, install the matching
optional dependency and register its provider on the `Runtime` used for
collection or compilation. Example 06
and the NumPy parts of examples 07 and 11 require NumPy; example 07 skips its
JAX part when JAX is unavailable.

## Share array buffers

Borrow immutable contiguous NumPy floating storage once, then pass the native
owner to multiple array functions. The borrowed view retains its source until
the last consumer releases it. This example creates an immutable source from
bytes before borrowing.

```python
import struct

import numpy as np

from calc_flow import array as cfa

source = np.frombuffer(struct.pack("=3d", 2.0, 4.0, 8.0), dtype=np.float64)
values = cfa.asarray(source, copy=False)
shared = values.to_numpy(copy=False)
if not np.shares_memory(source, shared) or shared.flags.writeable:
    raise RuntimeError("expected a shared read-only view")

average = cfa.rolling_mean(values, window=2)
if average.to_arrow().to_pylist() != [2.0, 3.0, 6.0]:
    raise RuntimeError("unexpected rolling mean")
```

Use `from_numpy` for a snapshot of a mutable ndarray. Use Arrow directly when
the source has nulls or bit-packed Boolean values. See the
[copy and lifetime contracts](python-api.md#native-arrays).

## Prepare a reusable batch array graph

For several named native array results, declare the inputs with `array_input`
and add each requested result to a batch `Program`. Use
`Program.prepare_arrays(runtime=runtime)` once and call `run` with new
`NativeArray` owners for each batch. For one call, use
`Program.collect_arrays(inputs, runtime=runtime)`. A multi-output indicator
such as `cfa.ta.bbands` evaluates once even when several result ports are
requested. Follow the [prepared Python API reference](python-api.md#prepared-native-array-graphs)
or run the [reusable graph example](../../examples/native_prepared_graph.py).

## Run one array calculation over history and live samples

Declare one native floating vector with `shape=(None,)`. Use the same
`rolling_mean`, `ewma`, or `rolling_std` expression to collect a historical
result or process new chunks in a caller-thread session.

```python
import calc_flow as cf
import calc_flow.array as cfa
import pyarrow as pa

runtime = cf.Runtime()
cfa.register_native(runtime)
x = cf.array_input("prices", dtype="float64", shape=(None,))
signal = x.rolling_mean(window=2)
values = cfa.from_arrow(pa.array([1.0, 3.0]))

batch = signal.collect_array({"prices": values}, runtime=runtime)
with signal.session(runtime=runtime) as session:
    streamed = session.push(values)

if not streamed.to_arrow().equals(batch.to_arrow()):
    raise RuntimeError("Stream session and batch collection produced different results")
```

To resume after a restart, pass `RunOptions(checkpoint_directory=path)` to both
sessions. Call `checkpoint()` before closing the first session and use
`restore=True` when opening the second. Push only samples after the saved
position. See [array sessions](python-api.md#native-array-sessions).

## Center and scale a native matrix

For a matrix expression `x` with shape `(N, K)`, subtract
`x.mean(axis=0, keepdims=True)` to center each column across the finite input.
Divide the result by `x.std(axis=0, keepdims=True)` to standardize columns
with nonzero standard deviation. Both reductions produce shape `(1, K)`,
which broadcasts across the rows.

For table data, use `linalg.from_columns(..., backend="native")` and
`axis=1, keepdims=True` to center each row independently. The result retains its
row origin for `table.attach_columns` in batch and stream plans. Column
statistics computed over an entire input are finite batch operations.

## Reuse static weights in batch and stream modes

Run [11_symbolic_static_matrix.py](../../examples/11_symbolic_static_matrix.py):

```bash
uv run --no-sync python examples/11_symbolic_static_matrix.py
```

The program declares table columns and a typed `weights` parameter, converts
the columns with `linalg.from_columns`, applies `linalg.matmul`, and attaches
the result with `table.attach_columns`. It asserts batch/stream result parity
and checks one-time weight placement for the stream job. It also demonstrates
the compilation error when the required provider has not been registered.

For batch use, the example calls `await program.collect_async` with logical
inputs `"prices"` and `"weights"` and reads logical output `"signals"`. The
weights value is an explicit `Batch.from_array(..., backend="numpy")`; the
selected runtime has `register_numpy(runtime)` installed. Default runtimes do
not register NumPy/JAX automatically.

Supply stream weights through `StreamingRunner(..., static_inputs={...})`.
The runner freezes and fingerprints their values before opening a source.
Recovery rejects changed weights against the saved checkpoint. JAX float64
declarations require JAX x64 support; types are not silently narrowed.

See [expression workflows](workflows.md#use-static-matrices-with-numpy-or-jax)
for the complete workflow and [static inputs](../table-engine/streaming-guide.md#static-inputs)
for validation and recovery behavior. Implementation and copy boundaries are
described separately in [symbolic compiler design](../symbolic-design.md).

## Advanced array and graph interfaces

Native `ArrayExpr.collect_array(inputs, /, *, runtime, options=None,
array_options=None)` returns one `NativeArray` from supported array or table
roots using an explicitly registered runtime. It is a blocking batch method;
see [native declaration collection](python-api.md#native-arrayexpr-declarations-and-collection).
Use `Program.prepare_arrays` or `Program.collect_arrays` for named native
batch results, `ArrayExpr.session` for ordered vector pushes, or an explicit
provider graph for array `Batch` outputs. The table-attached workflow uses
`compute`, `Program.collect` or `Program.stream` to return Arrow tables
and requires the declared matrix shape and row origin.

## Center an array

Run [06_numpy_array.py](../../examples/06_numpy_array.py):

```bash
uv run --no-sync python examples/06_numpy_array.py
```

The example calls `register_numpy(runtime)`, wraps `[1.0, 2.0, 4.0, 6.0]`
with `Batch.from_array(..., backend="numpy")`, and selects the external
`numpy:expression@1` provider. The expression `x - mean(x)` produces:

```text
[-2.25, -1.25, 0.75, 2.75]
```

Array expressions use a bounded allowlist of syntax and operations. Imports,
arbitrary attribute access, and arbitrary Python execution are unsupported.
This reduction is a batch operation. Stream array expressions must depend on
`x` and use the supported elementwise subset without calls or matrix
multiplication.

## Multiply table columns by weights

Run [07_array_and_dataframe.py](../../examples/07_array_and_dataframe.py):

```bash
uv run --no-sync python examples/07_array_and_dataframe.py
```

Here a dataframe means a `pyarrow.Table`. `table_matmul` selects ordered
columns `("quantity", "unit_price")`; its named inputs are `table` and
`weights`. A diagonal weight matrix doubles quantity and retains unit price:

```text
[[6.0, 10.0], [2.0, 12.0], [8.0, 10.0]]
```

Both array operands must use the selected backend, and their dimensions and
numeric types must be compatible. The output is an array `Batch`, accessed
through `.array`, rather than a table. The example checks shape, backend,
values, and preservation of the original table and weights. Although it reads
Arrow columns, this provider operation does not produce DataFusion metrics.

`table_matmul@1` is batch-only. To reuse weights in a continuous calculation,
use the expression matrix workflow above.

Next: [continuous streaming](../table-engine/streaming-guide.md).
