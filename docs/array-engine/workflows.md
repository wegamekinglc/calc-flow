# Array expression workflows

[Array engine](README.md)

## Use static matrices with NumPy or JAX

[`11_symbolic_static_matrix.py`](../../examples/11_symbolic_static_matrix.py)
declares a NumPy `weights` parameter, turns selected table columns into a dense
matrix, multiplies them, and attaches the named result column to the table. It
executes the same program in batch and segmented stream modes and verifies that
the immutable weights are placed once for the whole stream job.

```bash
uv run --no-sync python examples/11_symbolic_static_matrix.py
```

Register the provider on the `Runtime` used for analysis and compilation.
For declarations with `backend="numpy"`, register NumPy.

```python
from calc_flow import Runtime
from calc_flow.array import register_numpy

runtime = Runtime()
register_numpy(runtime)
```

For `backend="jax"`, install `calc-flow-python[jax]` and use
`calc_flow.array.register_jax(runtime)`.

[`07_array_and_dataframe.py`](../../examples/07_array_and_dataframe.py) runs the
equivalent public NumPy and JAX table-to-matrix boundary. A JAX float64
declaration additionally requires JAX x64 support; Calc Flow fails closed
rather than silently narrowing it. In a stream, pass declared values through
`StreamingRunner(..., static_inputs={"weights": weights})`. Static values are
latched and digested before any source opens, and a restart with different
bytes is rejected against the checkpoint lineage.

## Reuse a native batch graph

Use [prepared native array graphs](python-api.md#prepared-native-array-graphs)
to prepare one finite graph and bind a new set of owners on each run. The
[runnable example](../../examples/native_prepared_graph.py) checks Float64 and
Int32 outputs and Arrow buffer identity.
