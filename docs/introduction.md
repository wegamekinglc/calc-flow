# Introduction to Calc Flow

[Documentation](README.md) / 1. Overview

Calc Flow is a Python calculation library for Arrow tables and stateful streams.
Write calculations as immutable Python expressions, compute a finite dataset,
or keep the same calculation running as data arrives. The internal Rust runtime
owns table execution, state, and recovery.

## What you can do

- Calculate columns with Python operators, select and filter rows, and collect
  Arrow results: [batch guide](table-engine/batch-guide.md).
- Mix read-only DataFusion SQL with column expressions and reusable Python
  functions in one pipeline: [SQL pipelines](table-engine/batch-guide.md#compose-sql-and-python-pipelines)
  and [named SQL joins](table-engine/batch-guide.md#named-inputs-and-sql-joins).
- Register typed scalar UDFs and explicitly selected NumPy/JAX array providers:
  [batch guide](table-engine/batch-guide.md#registered-scalar-functions) and
  [array guide](array-engine/guide.md).
- Compute rolling features, cross-section statistics, and bounded event-time
  joins: [expression workflows](symbolic-workflows.md).
- Attach the latest historical value to each event with a bounded
  [backward ASOF Join](table-engine/asof-join-guide.md), preserving unmatched left rows.
- Iterate Arrow results from async sources with native state across batches:
  [streaming guide](table-engine/streaming-guide.md#first-python-continuous-job). Use explicit
  sources, sinks, and managed checkpoints for durable recovery.
- Route rolling/cross-section late input rows to a separate diagnostic table
  with [`LateOutputs`](table-engine/streaming-guide.md#route-late-rows), consuming both
  branches through one Program.
- Save [projects](projects-guide.md) as strict JSON or YAML. Use
  [native connectors](table-engine/connectors/README.md) to read files,
  versioned S3 objects, Kafka history, or database snapshots in batch mode.
  Stream inputs also include JetStream, MySQL binlog changes, HTTP, and WebSocket.

## The basic vocabulary

A `TableExpr` declares a table calculation; `t["price"]` selects a `ColumnExpr`.
Both Python and Rust have [typed DataFrame and SQL relation interfaces](table-engine/relational-frontends.md).
Python arithmetic, comparisons, and `&`, `|`, `~` compose expressions.
`with_columns`, `select`, and `filter` return new declarations without changing
inputs. `sql` adds a read-only query to that same graph. `pipe` applies a
reusable synchronous function to a declaration during construction.
`compute(data, build)` supplies the input schema and returns an Arrow table.
A `Program` gives reusable calculations named inputs and outputs; `stream`
exposes an owned async iterator over a running calculation, and `session`
returns a synchronous push session over one compiled stream plan.

For runtime integration, `Batch` is the immutable data envelope:

- table batches hold Arrow record batches;
- array batches hold an engine-owned native array or a payload for an
  explicitly selected external provider;
- metadata contains a source identifier, non-negative sequence, and
  JSON-compatible attributes.

A `Port` names an operator input or output and declares its batch kind and
optional exact Arrow schema. An operator performs one calculation. A pipeline
connects operators into a directed acyclic graph. Compilation validates the
connections and required registrations, then returns an execution plan.

A project is the data-only description of a graph and its execution settings.
A streaming job owns a running plan, its sources and sinks, and its lifecycle.
A checkpoint records a consistent source position and operator state from
which a compatible job can recover.

## A first calculation

This small batch calculation adds two Arrow columns:

```python
import pyarrow as pa
import calc_flow as cf

data = pa.table({"a": [1, 3], "b": [2, 4]})
result = cf.compute(data, lambda t: t.select(total=t["a"] + t["b"]))
assert result.to_pydict() == {"total": [3, 7]}
```

`compute` calls the synchronous builder once per call and executes the
returned expression in the Rust runtime. Repeated calls can reuse a
[compiled plan](table-engine/python-api.md#reusable-programs-and-collection)
with new input data. The result contains only `total`. The caller's Arrow
table remains unchanged. Run
[example 01](../examples/01_datafusion_pipeline.py) for order totals, named
outputs, projection, and filtering.

## Choose how to declare and execute a calculation

Start with `cf.compute(data, build)` or `await cf.compute_async(data, build)`
for calculations that need no ordering declaration. No explicit schema, input
name, `Batch`, runtime, or plan is needed for supported Arrow data. Types remain
strict; convenience execution does not coerce columns.

Use `cf.table_input(name, schema=...)` and
`cf.Program(name, mode="batch", outputs={...})`
for reusable declarations, named outputs, analysis, or project export.
Temporal calculations declare entity, event-time, and sequence keys on
`table_input`; see [temporal ordering](table-engine/python-api.md#temporal-ordering).
`TableExpr.collect` returns one Arrow table; `Program.collect` returns tables by
logical output name. Async forms use the same calculation and cancellation
contract. The array engine has blocking batch entry points that use an
explicitly registered runtime. `ArrayExpr.collect_array` returns one
`NativeArray` from native array or table/SQL roots. A pure array batch
`Program` can reuse a compiled graph via `prepare_arrays` or collect named
native results via `collect_arrays`. Table stream mappings accept native
arrays for static parameters. See [batch calculations](table-engine/batch-guide.md)
and the [array engine](array-engine/README.md).

Pass `options=cf.RunOptions(...)` when you need execution settings, DataFusion
parallelism, stream tuning, watermarks, or a checkpoint directory. The same
value can be reused by compatible entry points. See [Run options](python-api.md#run-options).

Use `TableExpr.stream(inputs)` or `Program.stream(inputs)` when data arrives
over time. A Program selects `mode="stream"` for streams and `mode="batch"`
for finite collection. Legacy `engine="streaming"|"sql"` remains an exclusive
alias for that construction choice. Enter
streams with `async with` and consume with `async for`. Declare schemas and
temporal ordering once; one native job retains state across batches.
The table form yields Arrow tables; a Program yields named `StreamOutput`
events. Inputs bind by logical declaration name. Event-time iterables default
to nondecreasing arrival times and watermarks that finalize earlier timestamps
before EOF. Select `watermarks` for disorder or source-provided progress; inputs
without event time need no progress configuration for stateless work. See the
[streaming guide](table-engine/streaming-guide.md#first-python-continuous-job).

Use `TableExpr.session()` or `Program.session()` when the application holds
each batch and wants its results returned by the same synchronous call. A
Python session compiles once and runs each `push`, `advance`, or `finish` on the
calling thread, returning the rows that call emits. By default the session
keeps its state in memory. Pass `RunOptions(checkpoint_directory=path)` for
durable v4 capture and `restore=True` in the options to resume the highest
complete epoch.
A session accepts one dynamic input feeding rolling, cross-section,
row-local expression, and union stages. Existing `push`, `advance`, `finish`, and
`close` calls may run inside an event loop. Construction, restore, and
`checkpoint()` reject one. See
[stream sessions](table-engine/python-api.md#stream-sessions). Rust exposes the same native
durability through `StreamSession::new_with_checkpoints`, `restore`, and
`checkpoint`; see
[caller-driven stream sessions](table-engine/rust-api.md#caller-driven-stream-sessions).

Convenience streams run without checkpoints by default.
`RunOptions(stream=cf.StreamRuntimeConfig(checkpointing=True))` adds temporary
managed checkpoints. Async iterable inputs provide
best-effort delivery without replay. For durable recovery,
transactional delivery, or explicit sink ownership, use a stable checkpoint
root and compatible sources and sinks. With native table connectors, await
[`program.start_stream_async`](python-api.md#native-stream-connectors).
For application-owned bindings, use `program.compile_stream()` and
`StreamingRunner`. A `SourceBinding` can also supply watermark progress to a convenience
stream; it does not make that temporary stream restartable.

For integrations needing diagnostics or owned plan state, compile and execute a
plan directly. `Runtime`, `Batch`, `PipelineBuilder`, and formula strings expose
advanced graph, UDF, provider, and lifecycle controls. Rust crate APIs are documented as
[runtime implementation and extension reference](rust-api.md).

## Supported boundaries

DataFusion 56 executes table expressions and SQL. SQL nodes accept one
read-only `SELECT` or CTE. Batch SQL supports multiple aliases and the native
[`ASOF JOIN`](table-engine/asof-join-guide.md#datafusion-asof-in-batch-sql). Streaming SQL
accepts one alias for append SQL, or the exact-schema
[UNION ALL subset](table-engine/relational-frontends.md#same-schema-union). Ordinary aggregates and `GROUP BY` emit a
full cumulative snapshot after each native batch by default. Eligible queries, including the supported
grouped ordered `LAST_VALUE`, update compact state; other aggregate shapes
retain input and rerun over its history. Other SQL evaluates each batch
separately. `cf.changelog_sql` and `TableExpr.changelog_sql` explicitly select
compact-only retract/upsert output for a single-alias stream aggregate. See
[SQL stream boundaries](table-engine/streaming-guide.md#stream-ownership-and-sql-boundaries)
and [changelog aggregate output](table-engine/streaming-guide.md#changelog-aggregate-output).
SQL output has a new row lineage and does not inherit temporal ordering.
Row-local expressions may follow append SQL; compute rolling features before
a SQL stage.

`cf.snapshot_sql(query, **tables)` adds stream-only SQL over complete latest
relations. Every data Batch replaces an alias, including empty data; all
aliases must initialize before output. Updates use latest-available relations,
EOF retains the last relation, and idle does not recompute. This does not
promise an atomic event-time cut or delta JOIN. Complete inputs/results must
fit edge budgets; the separate `sql_snapshot_state_budget` bounds current
relations and owned candidates/captures. Materialized convenience inputs are
delivered whole at snapshot ingress; sliced `SourceBinding.from_arrow` inputs
are rejected there, but may feed upstream append aggregates. Outputs currently
connect directly to sinks, and MVP ExactlyOnce is rejected. Durable recovery
needs an explicit runner, replayable sources and a stable state root; ordinary
iterables have no replay. See [snapshot SQL](table-engine/streaming-guide.md#complete-replacement-snapshot-sql)
and the [native account valuation example](table-engine/streaming-guide.md#account-market-values).

When aliases must agree on an application version, use
[`cf.aligned_snapshot_sql`](table-engine/streaming-guide.md#version-aligned-snapshot-sql).
Each direct, lossless source must support exact replay and label each complete
relation with a strictly increasing `cut_id`. The query runs once every alias
has supplied that version.

Recursive CTEs and the `generate_series` and `range` table generators are
rejected. Each DataFusion runtime accounts for its own memory reservations without
an implicit byte limit. SQL result collection stops above 100 million rows or
1 GiB of visible Arrow slices. These collection limits do not cap process RSS;
DataFusion can allocate one output batch before the result-size check runs.
Array providers are registered explicitly and use
a bounded expression language. Graphs exchange `Batch` values rather than
raw tables or arrays, and configuration contains data and registration
references rather than executable objects.

Projects use format `3`. Runner-managed and durable session checkpoints use
internal manifest version `4`, distinguished by `job_kind="runner"` and
`job_kind="session"`. Runner source history carries native v4 segment handles.
Managed recovery rejects legacy v3 manifests. To continue an old job on the
current runtime, start a new lineage and replay the input.
Public Rust `CheckpointManifest` v3 remains the direct state-transaction contract.
These protocol versions are separate from this checkout's package version
`2026.12.30`.

SQL checkpoints record the DataFusion engine version. DataFusion 56 rejects
SQL checkpoints created with DataFusion 55 or earlier. Resume those checkpoints
with the prior runtime and replay input into a new lineage when upgrading.
Native ASOF checkpoints use their own layout/accounting version `12` and
`arrow-columnar-60.2.0` encoding. Resume a layout `11` checkpoint with the
previous runtime and replay input into a new lineage when upgrading.
See [ASOF recovery](table-engine/asof-join-guide.md#recovery-status-and-delivery).

Streaming delivery is checked per output against source, operator, and sink
capabilities. Ordinary sinks can receive duplicates after recovery; exactly-once
delivery requires a compatible route and transactional or epoch-idempotent
sink evidence.

Continue to [getting started](getting-started.md), then choose a program from
the [example learning paths](examples.md). For implementation ownership, read
the separate [architecture guide](design.md).
