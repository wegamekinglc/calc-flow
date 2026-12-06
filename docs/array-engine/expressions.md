# Array expression lowering

[Engine index](README.md)

## Prepared native array graphs

Batch programs can lower named native array outputs through
`Program.prepare_arrays`. Each used native declaration has one input slot.
Operations are keyed by expression identity and lowered once, including an
indicator whose result ports feed more than one output. Outputs refer to
individual ports in declaration order.

The compiler creates an ordered array graph independently of project-v3.
Its inputs are explicit `array_input` declarations, and its operations
are the supported elementwise expressions and TA-Lib indicators. For
matrix operations, single-output collection with table sources or static
parameters, and streaming, use the compilation paths below.

See the [prepared Python API](python-api.md#prepared-native-array-graphs)
and [Rust graph format](rust-api.md#prepared-native-array-graphs).

## Native array compilation

Explicit `calc_flow.array.register_native(runtime)` installs the native array
batch factory, row-preserving table bridge and stateful sequence factory
atomically. Native `array_input` and static array parameters contain descriptors only. A single
ArrayExpr result may depend on native arrays, table/SQL roots and static
parameters together; `collect_array` returns one NativeArray. Table collection
and `compute` retain their Arrow table result contract. See
[native declarations and collection](python-api.md#native-arrayexpr-declarations-and-collection)
for input types, operations and limits.

The table selected by `from_columns` must be the same TableExpr node passed to
`attach_columns`; matching row facts, schemas or lengths do not establish this
identity. Reuse a filtered/projected table for both operations.

The native table bridge accepts homogeneous native columns, nullable until an
operation such as matmul rejects nulls. It permits row-preserving elementwise
work, a single matmul with an arbitrarily named direct static RHS, and rank-two
axis-one reductions. A vector attaches as one column. Rank-two transpose,
full/axis-zero reduction and unproved reshape erase the row origin; restoring
the shape or matching row counts cannot restore it. An independent dynamic
array declaration cannot attach by length alone. Non-row-preserving batch work
can execute after a table bridge boundary when collecting an array.

One attachment expression containing two matmuls is unsupported. A caller can
explicitly attach the first result, use `from_columns` on that new TableExpr,
perform the next matmul and attachment, then project final columns. Each table
stage has at most one matmul; no hidden columns are generated automatically.
Independent array collection may lower a matmul chain into separate batch IRs.

Static native parameters accept NativeArray or actual native array Batch values.
Capture one immutable Batch per logical parameter and share it across physical
aliases. The runtime shares validated canonical-body preparation and placement
within one run or job; each physical alias retains its own descriptor checks,
name-dependent digest-v1 hashing and recovery comparison before sources open.
This does not remove per-alias hashing work or introduce a serialized cache key.
NativeArray entries in TableExpr/Program stream mappings bind static parameters.
Use `ArrayExpr.session(runtime=runtime)` to push ordered chunks to one rolling
mean, EWMA or rolling standard deviation declared directly on a native
float32 or float64 vector with `shape=(None,)`. The session lowers to
`native:array_sequence@1` and returns a NativeArray for each push. See
[native array sessions](python-api.md#native-array-sessions) for capture and restore.

## Symbolic matrix compilation

For NumPy/JAX, a single table output shaped as `table.attach_columns(table_value, array,
names=...)` lowers the explicit table/array bridge to the selected
`numpy:symbolic_matrix@1` or `jax:symbolic_matrix@1` provider. The array may
contain `linalg.from_columns`, allowlisted elementwise arithmetic and boolean
operations, finite literals, and exactly one `linalg.matmul`. The static array
parameter named `weights` must occur exactly once in the entire array
expression, as that matmul's direct right operand. The selected column order is
semantic; every `linalg.from_columns` source must be the table being attached,
and the derived array may attach only to that same table node and row lineage.
Rank two, matching matmul inner dimensions, a known positive output width, and
one attached name per result column are proved before lowering. Cross-backend
composition fails closed.

Batch plans bind the table and weights as `input` and `weights`. Stream plans
instead declare `weights` as a project-v3 static array input, so only `input`
is a source binding. The runner latches the caller value before opening a
source, places it into NumPy or JAX once per job, retains that immutable
provider array for every micro-batch, and invokes the fused provider once per
accepted data micro-batch. Output metadata exposes `provider_calls: 1` and
`copy_bytes` entries `table_to_array`, `array_to_table`, and `weights`. The
`weights` entry mirrors `static_placement_bytes`: dtype width multiplied by
logical element count on first placement and zero on cached later
micro-batches. It is logical provider transfer, not peak memory, process RSS,
or the transient internal snapshot clone. Results are row-axis independent and
therefore invariant to source segmentation within the normal NumPy/JAX
floating tolerance.

Selected Arrow columns must be unique, non-null primitive numerics with one
dtype. The provider chooses a lossless common backend dtype with the weights
before staging; float32/float64 promotes to float64. JAX rejects a required
float64 path when x64 is disabled and accepts it when `JAX_ENABLE_X64=true`.
Runtime-dependent schema, null, weight backend/shape, and output row-count
checks happen before attachment and report the failing provider field.
