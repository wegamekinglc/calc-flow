# Symbolic compiler design

[Documentation](README.md) / 4.3 Symbolic compiler design

The expression compiler implements the declarations exported from the Python
application API. Its implementation remains under `calc_flow.symbolic` and turns
immutable expressions into the native project graphs also used by direct builders.
It owns declaration identity, static analysis, and lowering. Native operators and runners own data execution,
event-time progress, and recovery. For usage, read
[expression workflows](symbolic-workflows.md); for accepted declarations, use the
[expression API](symbolic-api.md).
The [table expression compiler](table-engine/compiler.md) details schema planning,
physical bindings and native state sharing.

## Declaration and analysis

Expressions form an immutable directed acyclic graph. Typed inputs, ordered
features, and outputs contribute to a runtime-independent program fingerprint.
Structural identity allows shared expressions without evaluating data or
mutating caller declarations.

`Program.analyze` selects a default runtime when omitted and consumes one
immutable capability snapshot from the selected runtime. It checks
types, row lineage, symbolic dimensions, attachment compatibility, ordering,
state requirements, and stream safety. Issues have stable paths and codes.
Analysis and compilation are separate: the declaration catalog includes
aggregate-free event windows and standalone array forms without executable
lowerers. Compilation checks the supported shape and reports an error before
execution.

The implementation lives in
[nodes.py](../python/calc_flow/symbolic/nodes.py),
[program.py](../python/calc_flow/symbolic/program.py), and
[analyzer.py](../python/calc_flow/symbolic/analyzer.py).

## Static values and matrix placement

A supported symbolic matrix segment fuses table-to-array conversion,
allowlisted elementwise work, one direct static-weight matmul, and result
attachment into a registered `symbolic_matrix@1` provider. Table row lineage,
backend, dimensions, and output names must be proved before lowering.

The runner validates and latches static inputs once before opening sources.
[static_input.rs](../crates/calc-flow/src/static_input.rs) defines the canonical
`calc_flow.static_input.digest.v1` tagged-byte encoding and SHA-256 digest.
The encoding follows logical values independently of batch chunking,
dictionary layout, and array strides, and canonicalizes NaNs per dtype.
The source defines the exact accepted types and byte grammar.

Declarations enter the plan fingerprint; payload digests enter the checkpoint
manifest. Changing weights therefore reaches the same lineage and fails the
digest check before opening a source. Payloads and backing memory are not
exposed through status or diagnostics.

Provider placement runs on a blocking worker and caches only the successfully
placed immutable value after a cancellation check. `static_placement_bytes`
counts logical provider transfer, not peak memory or RSS. During first
placement, snapshot carriers, a Python host list, NumPy storage, and a JAX
device value can coexist. Subsequent micro-batches reuse the placed weights.

## Compile cache and inspection

Each [Runtime](../python/calc_flow/pipeline.py) keys its symbolic compile cache
by program identity, execution mode, declarations, and capability/version facts.
Explicit batch compilation can return the same plan for a matching key.
Stream entries retain successfully compiled immutable project JSON. Each
stream compilation creates a fresh owning plan because the runner consumes
it. Each `stream` result owner keeps state in its own native job. A restart
requires a new plan, bindings and runner. `Program.to_project` exports data
without creating a plan.

Table `compute` and `collect`, including their async forms, can reuse lowered
project JSON and binding names. A separate cache on the same runtime holds
up to 128 compiled plan templates. The key combines the program fingerprint,
DataFusion configuration and ordered input declaration digests. On a hit,
the [collection adapter](../python/calc_flow/compute.py) forks the stateless
plan and binds the current inputs. Forks share the compiled graph and its
query templates. Execution state stays local to each call. Plans containing
external batch operators require separate compilation. Convenience calls
leave explicitly compiled plans and their state untouched.

An independent runtime-local schema cache holds at most 128 immutable Arrow
schemas. Its key contains the ordered projection, filter, and exact serialized
input schema for expression planning. SQL entries include query text and sorted
alias/schema pairs. Only successful native planning enters the cache. Successful
registrations clear it alongside the compile and collection plan caches.
The schema cache retains only planning metadata. It stores no user rows,
running state or DataFusion sessions.

`Program.explain` reports deterministic physical sharing and state/copy facts,
not a measurement of latency, peak memory, or throughput. Execution timings,
job status, and the [benchmark suite](benchmark-suite.md) provide measurements.

The relevant runnable examples are
[09](../examples/09_symbolic_financial_features.py),
[10](../examples/10_symbolic_streaming_recovery.py),
[11](../examples/11_symbolic_static_matrix.py),
[12](../examples/12_symbolic_stream_join.py),
[13](../examples/13_symbolic_relational_dag.py), and
[event-window aggregation](../examples/36_symbolic_event_window.py).

Next: [verification](verification.md).

## Moved sections

The following section links lead to the table engine documentation.

<a id="native-rolling-state"></a>

[Native rolling state](table-engine/compiler.md#native-rolling-state)
