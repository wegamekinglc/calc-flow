# Table engine Python API

[Engine index](README.md)

Use the [SQL engine guide](sql-engine.md) for query and result semantics.
Use the [streaming engine guide](streaming-engine.md) to choose between
[owned results](#streaming-results), [caller-driven sessions](#stream-sessions),
and an [explicit runner](#streaming-runner).

## Compute Arrow data

```python
import pyarrow as pa
import calc_flow as cf

data = pa.table({"a": [1, 3], "b": [2, 4]})
result = cf.compute(data, lambda t: t.select(total=t["a"] + t["b"]))
assert result.to_pydict() == {"total": [3, 7]}
```

`cf.compute(data, build, /, *, runtime=None, options=None) -> pyarrow.Table`
accepts an Arrow `Table`, `RecordBatch`, or table `Batch`. It derives the
supported field types, nullability, and column order from that input, calls the
synchronous builder exactly once with a `TableExpr`, and executes its returned
table declaration.
The builder must return `TableExpr`; asynchronous builders and other return
values fail before native execution. Builder exceptions keep their traceback.

`cf.compute_async(data, build, /, *, runtime=None, options=None)` returns an
awaitable Arrow table. Its builder and declaration preparation run when called;
awaiting it drives cancellation-aware native execution. `compute` rejects a running event loop
before invoking the builder. Both forms accept keyword-only `runtime` and
`options`.

Arrow schema and field metadata are omitted only from the internal execution
schema. The caller's objects and their metadata remain unchanged, and a table
`Batch` retains its `Batch.metadata`. Column buffers remain shared. Keep their
underlying storage read-only until execution completes; this is not a deep
copy of table contents. Async collection copies input mappings and captures
`Batch` references at call time, before awaiting execution.

Zero-column Arrow inputs can still contain rows. Metadata normalization
preserves those row counts for `compute`/`compute_async`, `TableExpr` and
`Program` collection (including async forms), and async iterable stream
inputs. Projecting a literal over a three-row, zero-column input therefore
produces three result rows.

### Temporal ordering

`compute` and `compute_async` infer an input with no ordering declaration.
For temporal calculations, set `entity_by`, `event_time`, and `sequence_by` on
`cf.table_input`, apply the same synchronous builder to that declaration, and
collect the returned table expression.

The [financial example](batch-guide.md#financial-expressions) declares `source`
for its `quotes` data and `signals` builder. Use
`signals(source).collect(quotes, runtime=runtime, options=options)` or
`await signals(source).collect_async(quotes, runtime=runtime, options=options)`;
both execution arguments remain optional. Named-output programs use
`Program.collect` or `Program.collect_async` with the same declared inputs.

Rolling and cross-section calculations require explicit `entity_by`,
`event_time`, and `sequence_by` declarations. Rolling event time must be a
non-null `timestamp[us, UTC]` field. Ordinary Arrow inference makes timestamp
fields nullable, even when no value is null; supply an explicit non-null schema
as in [example 09](../../examples/09_symbolic_financial_features.py). Event windows
have their own [timestamp contract](expressions.md#schema-and-geometry).

## Table expressions and names

Use `import calc_flow as cf`. `cf.table_input(name, /, *, schema, entity_by=(),
event_time=None, sequence_by=())` accepts a `pyarrow.Schema` or ordered
`Sequence[cf.Field]`. Declarations contain schema and expression structure;
they do not retain live data. `cf.lit(value)` constructs a scalar expression from
`None`, `bool`, `int`, finite `float`, or `str`. Cast an untyped null explicitly when its type cannot
be inferred.

| Operation                                      | Meaning                                                             |
|------------------------------------------------|---------------------------------------------------------------------|
| `t["price"]`                                   | Select one named column expression                                  |
| `+`, `-`, `*`, `/`, `%`, unary `-`             | Compose arithmetic, including reflected scalar arithmetic           |
| `==`, `!=`, `<`, `<=`, `>`, `>=`               | Build comparison expressions                                        |
| `&`, `\|`, `~`                                 | Compose boolean expressions; parenthesize comparisons               |
| `t.with_columns(mapping, **named)`             | Append named expressions; `mapping` is optional                     |
| `t.select(*columns, **named)`                  | Keep literal column names, then append named expressions in order   |
| `t.filter(predicate)`                          | Keep rows matching a boolean `ColumnExpr` over that table           |
| `expression.pipe(function, *args, **kwargs)`   | Apply a synchronous declaration function once                       |
| `t.sql(query)`                                 | Add SQL using this table as the local alias `input`                 |
| `t.changelog_sql(query)`                       | Declare compact stream changelog SQL using local alias `input`      |
| `expression.identical(other)`                  | Compare structural identity as a Python boolean                     |

Use `&`, `|`, and `~` instead of `and`, `or`, and `not`; converting an expression
to `bool` fails. Chained comparisons, `**`, and `//` are unsupported.
The `%` operator computes the remainder with the sign of the dividend for
matching numeric types. For an Int64 column `x` containing `-5`,
`t["x"] % 4` yields `-1`. Reflected expressions such as `10 % t["x"]`
also work.
`select` requires at least one column and takes literal column-name strings,
not formula source. Use named arguments for calculations. `with_columns` also accepts a `FeatureSet`
and copies mappings in insertion order before appending keyword entries.

Named columns are append-only: they cannot replace an existing input column.
`select` follows this rule for its named expressions even if the original column
is not selected. Duplicate names across mappings/keywords or projected/derived
columns fail; use a new output name. Expressions in one `with_columns` call refer
to its input table, so build another table stage before referencing a derived
column. Cross-input or incompatible row-lineage arithmetic fails analysis.

Types are strict. Ordinary integer Arrow columns and integer literals do not
silently promote for arithmetic. For floating division of integer `gross`, use
`cf.row.cast(gross, "float64") / 10.0`, as in
[example 01](../../examples/01_datafusion_pipeline.py). Unsupported Arrow types or
field names fail with an input/field path. Fields and derived column names must
satisfy the portable identifier rule `[A-Za-z_][A-Za-z0-9_]*`; rename columns in
Arrow before declaring them if necessary. String literals are values, never
parsed as formulas.

## Reusable programs and collection

`cf.Program(name, /, *, mode=..., inputs=None, outputs=())` accepts outputs as a mapping
in insertion order or a sequence of `(name, TableExpr | ArrayExpr)` pairs. Omitting
`inputs` discovers reachable table inputs, native array inputs and parameters in
deterministic order,
including when outputs are added later with `program.output(...)`.
Explicit input sequences are respected, including `inputs=()`; missing referenced
inputs become analysis errors. Conflicting roots with the same name fail.
Declarations and output mappings are copied and remain immutable.
Pass exactly one of `mode="batch"|"stream"` or legacy
`engine="sql"|"streaming"` when constructing the program, before adding declarations.
Omission, explicit `None`, and supplying both are errors.
`program.execute(inputs)` uses the selected mode. Immutable `with_input` and
`output` calls preserve it and reject incompatible graph shapes. The same
declarations retain their fingerprint in either mode. Use
`program.for_mode("batch"|"stream")` to copy the declarations into an
independent wrapper for the other lifecycle. Opposite-mode execution raises
`RuntimeError`. An explicit mode on `analyze` and `explain` selects
hypothetical diagnostics. Compilation, export, and execution use the
Program's mode.

| Method                                                                                                                                                                 | Result and input contract                                                      |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| `table_expr.collect(inputs, /, *, runtime=None, options=None)`                                                                                                         | One Arrow table; one table root accepts data directly, otherwise use a mapping |
| `array_expr.collect_array(inputs, /, *, runtime, options=None, array_options=None)`                                                                                    | One NativeArray from native array/table roots; explicit registered Runtime     |
| `program.collect(inputs, /, *, runtime=None, options=None, portability=None)`                                                                                          | `dict[str, pyarrow.Table]` in logical output order. Supply an input mapping.   |
| `cf.Program(name, mode=...)`                                                                                                                                           | Require `"batch"` or `"stream"`; legacy engine is an exclusive alias           |
| `program.execute(inputs, /, *, runtime=None, options=None, portability=None, config=None, watermarks=None)`                                                            | Named Arrow tables in batch mode or owned `StreamOutput` events in stream mode |
| `table_expr.collect_async(...)` / `program.collect_async(...)`                                                                                                         | Awaitable forms of the same contracts                                          |
| `table_expr.stream(inputs, /, *, runtime=None, options=None, config=None, watermarks=None)`                                                                            | Owned async iterator of Arrow tables                                           |
| `program.stream(inputs, /, *, runtime=None, options=None, portability=None, config=None, watermarks=None)`                                                             | Owned async iterator of named `StreamOutput` events. Supply an input mapping.  |
| `program.start_stream_async(sources, sinks, /, *, checkpoint_directory, runtime=None)`                                                                                 | Awaitable managed `StreamingJob` for native table connectors                   |
| `program.analyze(runtime=None, /, *, mode=None, options=None)`                                                                                                         | Immutable analysis result. Defaults to the Program's mode.                     |
| `program.explain(runtime=None, /, *, mode=None, options=None)`                                                                                                         | Deterministic explanation text                                                 |
| `program.compile_batch(runtime=None, /, *, options=None, portability=None)`                                                                                            | Explicit batch execution plan                                                  |
| `program.compile_stream(runtime=None, /, *, options=None, allowed_lateness_micros=0, late_policy="error", portability=None)`                                           | Explicit stream plan for a runner                                              |
| `program.write_async(sources, sinks, /, *, operation_id, runtime=None, options=None, portability=None)`                                                                | Awaitable local Parquet publication receipt                                    |
| `program.to_project(runtime=None, /, *, mode=None, options=None, allowed_lateness_micros=0, late_policy="error", sources=None, sinks=None, checkpoint_directory=None)` | Validated, data-only project-v3 document for the selected mode                 |

`BatchExecutionPlan.external_inputs` and `.external_outputs` are deterministic
tuples of physical binding names. Use them when executing a reloaded project;
they do not restore the symbolic Program's logical alias mapping.

`program.collect_schema(runtime=None, /, *, mode=None)` returns exact named
Arrow schemas. `table_expr.collect_schema(*, runtime=None, mode="batch")` returns
one schema. Both plan without data and reject an active event loop; use a worker
for schema planning from async code. See [relation frontends](relational-frontends.md)
for the lifecycle, compatibility and export contracts.

Use `AnalysisOptions` with `analyze` and `explain` to inspect comparison
premises. The `portability` argument takes a `PortabilityRequest` and requires
the comparison to be supported before compilation or execution. See
[query history and portability](query-history-portability.md).

`execute` accepts [`RunOptions`](../python-api.md#run-options) for either
lifecycle. Batch mode delegates to `collect` and also accepts
`ExecutionOptions`. Stream mode delegates to `stream` and accepts the
named controls `config` and `watermarks`. Supply each setting once.
Consume streaming results with `async with` and `async for`.
See [example 29](../../examples/29_sql_stream_switch.py) for both modes using the
same SQL declaration.

Collection mappings use declared input names, and the returned mapping uses
logical output names. Missing, extra, or wrong-kind inputs fail with named paths.
Static array parameters require explicit provider registration on the selected
runtime. Native parameters accept a NativeArray or a native array Batch;
NumPy/JAX parameters use `Batch.from_array`. Table collection returns tables;
collect one native ArrayExpr with `collect_array`. Mixed table/array Program
results remain unsupported. See the
[capability matrix](../symbolic-api.md#symbolic-declarations-and-static-analysis).

Omitting `runtime` for table collection selects the process default `Runtime`.
Pass one explicitly for registered providers or UDFs. Native `collect_array`
requires an explicit runtime.

Repeated `compute` and table `collect` calls on the same runtime, including
async calls, can [reuse a compiled stateless plan](../symbolic-design.md#compile-cache-and-inspection).
Each call binds the current inputs to an independent plan. Rolling history
starts empty even when calls overlap. Plans with external batch operators
compile separately on each call. Convenience calls leave the plan returned
by `Program.compile_batch` untouched. Use that explicit plan for state reuse,
snapshot/restore/reset, timings and DataFusion metrics.

Each compiled batch graph can retain up to eight input-free DataFusion query templates
for repeated immutable queries whose physical plans contain only
data-independent operators (projections, filters, aggregates, unions, sorts
and repartitions) over in-memory scans of the registered tables. Joins keep
planning every run because their build side is chosen from statistics, and
limited queries keep planning because top-k operators carry execution-updated
pruning filters.
For eligible native `GROUP BY` queries with up to 4,096 input rows, a template
stores the grouping and aggregate rules. Each call checks the current keys
and computes fresh results. Larger inputs and null keys trigger replanning
when the native template cannot be used.
Reuse requires the same query, aliases, exact Arrow schemas including metadata,
and effective partition count. The compiled graph owns its configuration and
UDF snapshot. Independent plans forked from that graph share its templates.
Each execution binds new rows into a fresh physical tree and keeps its own
memory accounting, metrics and cancellation. Ineligible queries use normal
planning.

Project export saves the native graph with input placeholders or
[connector bindings](projects.md). Live data, builder functions, Python
expression objects, logical aliases, and running state stay out of the
document. Reloaded projects and explicit runners use physical binding names.
See [project export and reload](../projects-guide.md).

## SQL and pipeline composition

`cf.sql(query: str, /, **tables: TableExpr) -> TableExpr` declares lazy,
read-only DataFusion SQL. Aliases are explicit portable identifiers bound to
table declarations; at least one is required. Raw Arrow data are supplied only
at execution. `t.sql(query, /)` is the single-table form with local alias
`input`. Query results have a natively planned schema, so `select`,
`with_columns`, `filter`, and column arithmetic can follow SQL without a manual
result schema or an intermediate collection. Duplicate SQL output names fail.

`expression.pipe(function, /, *args, **kwargs) -> R` invokes
`function(expression, *args, **kwargs)` once during declaration. It works for
table and column expressions, retains the function's return type, and may
return a Program for multiple outputs. It rejects awaitable results; a builder
exception retains its original traceback. These functions are never runtime
UDFs or serialized callbacks.

See the complete [SQL and Python pipeline](batch-guide.md#compose-sql-and-python-pipelines)
and [multi-input SQL example](#multi-input-sql). SQL output has a distinct row
lineage and does not inherit entity, event-time, or sequence ordering. Row-local
work after SQL and rolling before SQL are supported. A deterministic single-input
row-local SQL stage can feed a fixed UTC event window if it passes the time
column through or renames it. See the
[composition reference](expressions.md#sql-composition) for supported paths.

Batch SQL accepts multiple aliases. Append stream SQL accepts one alias or the
exact-schema [UNION ALL subset](relational-frontends.md#same-schema-union).
By default, queries with ordinary aggregates or `GROUP BY` accumulate state
across batches and emit the full current result after each batch:
`SELECT SUM(value) AS total` emits `1`, then `6` for input batches `[1]` and
`[2, 3]`. A grouped result includes unchanged groups in each snapshot.

`cf.changelog_sql(query: str, /, **tables: TableExpr) -> TableExpr` and
`t.changelog_sql(query, /)` explicitly select changelog output for one
single-alias stream aggregate. This mode requires compact execution; batch,
multi-alias, latest-relation, non-aggregate, and unsupported aggregate shapes
are rejected rather than falling back to retained input. Outer
`ORDER BY`/`LIMIT` is unsupported. Every `GROUP BY` expression must appear
exactly once in the final projection as the same typed expression or an alias,
without a cast; a global aggregate uses the singleton empty key.

The projected SQL fields are followed by non-null Utf8 `_cf_op`, whose values
are `"retract"` and `"upsert"`; a user output field with that name is rejected.
Both operations carry the complete projected row. Changes use ascending
internal group-ID order, with the old-row retract before the new-row upsert.
Newly visible groups upsert only, groups leaving `HAVING` retract only, and
unchanged visible rows emit no operations. Comparison includes nulls and exact
floating-point bit patterns. Restore continues from committed state without
bootstrap upserts. See
[changelog aggregate output](streaming-guide.md#changelog-aggregate-output)
for flush and delivery boundaries. Existing `cf.sql`, `TableExpr.sql`, and
`snapshot_sql` declarations are unchanged.

By default, retained SQL input has no fixed row or
byte cap. Set `StreamRuntimeConfig.sql_state_budget` to
`StateBudget(20_000_000, 8 << 30)` to limit cumulative accepted input, including
compact execution. Eligible aggregates keep compact state; unsupported shapes
recompute over retained input, so their memory, checkpoint size, and query cost
grow with stream length. Set `sql_compact_state_budget=StateBudget(100_000, 64 << 20)`
to require compact execution and limit each aggregate node's live groups and
conservative owned bytes. For this field, `StateBudget.max_rows` counts live
groups, including null-only groups. Owned bytes include keys, winners, complete
ordering tuples, capacities, cached results, dirty tracking, checkpoint caches
and the simultaneously held installed/candidate state. Held captures remain
charged until released. This separate budget defaults to `None`; input/output,
validation and serialization scratch use separate engine reservations. It is
not a serialization-peak or RSS limit. Both budgets apply when configured
together; neither changes the semantic plan fingerprint.

Grouped ordered `LAST_VALUE` can compact when it has one built-in aggregate,
direct group/value/ordering columns, supported types and the certified default
DataFusion execution model. The value supports integer/Float32/Float64;
ordering supports integer/Timestamp columns. Unsupported shapes use retained
execution unless an explicit compact budget requires rejection. Empty first
input defers the ordered physical proof; compact admission fixes the mode.
Explicit budgets reject unsupported aggregates/UDFs at schema preflight when
possible, otherwise before the first nonempty input commits or emits. Native
job failures propagate through convenience streams as `StreamingRuntimeError`.

Ordering uses the parsed per-term direction/null placement: defaults are
`ASC NULLS LAST` and `DESC NULLS FIRST`. Equal complete tuples keep the first
encountered winner. Default/`RESPECT NULLS` can select null; `IGNORE NULLS`
skips null values but preserves null-only groups. Declare a business sequence
in the SQL ordering tuple if needed; no tie-breaker is implicit. Default full
snapshots still cost O(keys) output work and have no fixed RSS guarantee.
See [ordered LAST_VALUE](streaming-guide.md#compact-ordered-last_value) for
the exact MVP shape and existing runtime evidence.

Compatible layout-3/4 checkpoints remain supported. Nonempty retained state
does not automatically migrate and conflicts with an explicit compact budget;
use a new lineage/state root and replay to switch. Ordered layout-5 full/delta
recovery checks identity, typed state and actual fees under current budgets,
rejecting unknown/corrupt state atomically. See
[SQL recovery compatibility](streaming-guide.md#sql-aggregate-recovery-compatibility)
and [SQL stream boundaries](streaming-guide.md#stream-ownership-and-sql-boundaries).
SQL without aggregation remains batch-local,
as do SQL window functions when used without a grouped or ordinary aggregate.
In default mode, `ORDER BY` and `LIMIT` apply to each emitted snapshot.

`cf.snapshot_sql(query: str, /, **tables: TableExpr) -> TableExpr` provides
stream-only SQL over complete replacement relations, including multiple
aliases. Inputs need fixed Arrow schemas and valid SQL aliases without
case-insensitive duplicates.
Each data Batch (all RecordBatches together) replaces one relation. Empty data
initializes or clears it; missing data does not. After all aliases initialize,
each update emits one complete latest-available result. EOF retains the last
relation, idle does not recompute, and no cross-source event-time atomicity or
delta JOIN is promised. The output has new lineage, no inherited ordering and
must connect directly to sinks in this MVP.

Set `StreamRuntimeConfig.sql_snapshot_state_budget=StateBudget(rows, bytes)`
to bound each node's total latest rows and conservative owned state, including
installed/candidate relations and held captures. It defaults to `None` and is
independent of the two append-SQL budgets. Every full input/result must fit its
edge budget; oversize fails without splitting. Convenience materialized inputs
at snapshot ingress are delivered whole; explicit `SourceBinding.from_arrow`
is rejected there, including through row-local expressions, because it slices
tables. It can still feed an upstream append aggregate. Custom sources own the
complete-message boundary.

Durable recovery requires an explicit runner, replayable source bindings and a
stable checkpoint root. Ordinary iterables have no replay, even with temporary
checkpoints enabled. Snapshot initialization and relations restore together
with upstream state, with strict identity/version/digest/current-budget checks.
MVP ExactlyOnce requests involving this node are rejected before sources open.
See [snapshot semantics, budgets and recovery](streaming-guide.md#complete-replacement-snapshot-sql)
and [example 31](../../examples/31_streaming_account_market_values.py).

Use `cf.aligned_snapshot_sql(query: str, /, **tables: TableExpr) -> TableExpr`
when every alias must supply the same application version. Declare each alias
with `cf.table_input` and bind a lossless, exactly replayable source directly
to it. Each `Batch` carries a complete relation and a strictly increasing
`cut_id` in its metadata. The sink receives one result per complete cut with
the same ID. See [version-aligned snapshot SQL](streaming-guide.md#version-aligned-snapshot-sql)
for pending cuts, state limits, and recovery.

## Streaming results

`TableExpr.stream(inputs, /, *, runtime=None, options=None, config=None,
watermarks=None)` returns `StreamResults[pyarrow.Table]`.
`Program.stream(inputs, /, *, runtime=None, options=None, portability=None,
config=None, watermarks=None)` returns `StreamResults[StreamOutput]`. Use
[`RunOptions`](../python-api.md#run-options) or the existing named controls. Both require
`async with` and `async for`; there is no blocking convenience stream. Run the
[stateful pipeline](../../examples/33_streaming_pipeline.py) and
[named-output example](../../examples/34_streaming_outputs.py), or follow the
[streaming guide](streaming-guide.md#first-python-continuous-job).

For [native stream connectors](../python-api.md#native-stream-connectors),
bind every dynamic input with `cf.io.stream_source` and set its watermark
policy on that declaration. Mixing native and application-owned dynamic
sources or passing a separate watermark policy raises `ValueError`.

For application-owned sources, pass an Arrow `Table`, `RecordBatch`, table
`Batch`, a non-empty sequence of those values, an `AsyncIterable` of those
values, or a `SourceBinding`. Sequences are schema-checked and concatenated into
one materialized input, so they keep the native source and record boundaries
without a Python source call per batch. Each supplied RecordBatch, including an
empty one, keeps its boundary; Tables use their Arrow-exported boundaries.
Zero-column inputs keep their row counts.

`TableExpr.stream` and `Program.stream` capture sequence item references
at call time by default. With a portability request or `latest_relation`,
`Program.stream` captures `list` and `collections.UserList` items immediately
and reads other sequences after the [query checks](query-history-portability.md)
pass on context entry. To capture a custom sequence's items earlier, convert
it to a tuple before calling `stream`.

A native Arrow source imports the data once and slices it within
`config.edge_budget`. When every dynamic input uses that source, a bounded
native result queue also avoids Python sink calls per batch. At snapshot SQL
ingress, pass a single materialized table, record batch or table `Batch`.
The iterable adapter delivers it as one complete relation that must fit the
budget. Sequences and sliced Arrow bindings are rejected there.

With `SourceProvidedWatermarks`, an async iterable may also yield
`Watermark` values. A single-table root without static parameters accepts
that source directly. Otherwise pass a mapping by logical declaration name.
A Program always requires a mapping. Static parameter entries hold
the declared table data, a `NativeArray`, or an array `Batch`. The runner
latches them once. Register the array backend on the selected runtime,
using `calc_flow.array.register_native(runtime)` for native arrays.
All outputs must be table expressions.

Construction copies input and watermark mappings and captures source and
`Batch` references without consuming async iterables or starting the job.
Arrow buffers stay shared and read-only.
Context entry validates inputs, compiles one fresh native stream plan, and
starts one native job. Native state persists across input batches; a new
`stream` call creates a new owner and fresh state. Ordinary iterables enforce
the declared Arrow schema and finite row/byte limits from
`config.edge_budget`. They provide no replay. A supplied `SourceBinding` keeps
its actual capabilities and watermark policy.

With `watermarks=None`, an iterable or materialized input declaring `event_time` must have
non-null, nondecreasing timestamps in arrival order across rows, batches, and
all entities in that source. The native runtime generates a watermark at
`max_seen - 1 microsecond` with a zero emission interval: it arms no watermark
timer and publishes the watermark behind each data batch that advances the
observed maximum. Equal timestamps may span batches; the latest timestamp stays
open until a larger one arrives, explicit progress is supplied, or the source
ends. Finalized rolling results for earlier timestamps therefore follow each
advancing batch without waiting for a timer or EOF. A decrease fails; the
adapter does not sort or drop rows. Inputs without event time use disabled
watermarks, and stateless expressions and SQL produce results as batches
arrive.

`watermarks` accepts an existing `WatermarkPolicy` for one dynamic input or a
mapping by logical dynamic input name. Omitted mapping entries use the default.
Select `BoundedOutOfOrderness` for disorder, `SourceProvidedWatermarks` for
iterable-provided progress, or `DisabledWatermarks` for intentional EOF-driven
finalization on supported graphs. ASOF rejects disabled watermarks on every
reachable source before startup. Explicit policies replace the default order
validation. Unknown or static names, invalid policies, and overrides of a
`SourceBinding` fail.
See [watermark policies](streaming-guide.md#watermark-policies) for inclusive
cutoffs, late-data errors, and multi-source progress.

`SourceBinding.from_arrow(data, *, budget=None, watermark_policy=None)` supplies
the same native source to an explicit `StreamingRunner`. `budget` defaults to
`EdgeBudget()` and must fit the runner's edge budget. Its default watermark
policy is `DisabledWatermarks`; select `BoundedOutOfOrderness` explicitly for
event-time progress. This factory cannot provide native watermarks.
The explicit factory preserves the imported Arrow schema and table `Batch`
metadata; expression streams normalize schema metadata as ordinary iterables do.
Each runner has an independent cursor; the reusable binding retains its imported
buffers until released. Jobs release their own references on close, including
failure and cancellation. Slices can retain larger backing allocations: logical
edge byte limits do not bound input storage or process RSS. Neither this cursor
nor opt-in temporary convenience checkpoints provide persistent replay or
exactly-once delivery.
Readers and arbitrary Arrow stream providers are not accepted by this factory.

`SourceBinding.from_complete_ticks(data, *, event_time, budget=None)` accepts
one materialized Arrow table, record batch or table `Batch`. It validates the
whole input at binding construction. The named microsecond timestamps must
be non-null and nondecreasing. Each batch ends at a timestamp boundary and
is followed by an inclusive source watermark at that timestamp. The source
can group rows across Arrow chunks. A timestamp that exceeds either budget
alone raises `ValueError`. Empty records produce no events. The binding owns
its watermark policy, retains the imported buffers and an immutable list of
cuts, and has no durable replay. Snapshot SQL requires whole relations and
rejects this binding.

`Runtime.single_worker()` creates a runtime with separate registrations and
caches. All such runtimes share one process-local Tokio worker for native
execution, including the stream driver. `runtime.worker_threads` reports the
worker count of that runtime's Tokio executor. Python callbacks still run on
their event loop. Default runtimes and process CPU affinity are unchanged.
See [cross-section execution choices](streaming-guide.md#cross-section-execution-choices).

`StreamResults` supports async context management, async iteration, idempotent
`aclose()`, and a `job` property available after successful entry. A context
can be entered once, and only one consumer can call `__anext__` at a time.
The native job and bounded output queue apply backpressure. Completion drains
queued output and settles cleanup. Early exit, exceptions, and cancellation
cancel live work and await source/job/task cleanup. Native failure raises
`StreamingRuntimeError` with safe structured details.

`StreamOutput` is an immutable `name: str` / `table: pyarrow.Table` event.
Outputs are ordered within each name; independent outputs have no promised
combined order or synchronized dictionary. Do not assume one result table per
source batch. Results omit native `Batch` metadata and do not acknowledge
application delivery.

`StreamRuntimeConfig.checkpointing` is `bool | None` and defaults to `None`,
which selects the entry point's mode. Convenience streams (`TableExpr.stream`,
`Program.stream`, and streaming `Program.execute`) resolve `None` to
checkpointing off, so a config that only tunes other fields, such as
`StreamRuntimeConfig(edge_budget=...)`, also runs without checkpoints. These
jobs create no checkpoint storage, take no snapshots, and admit operators
without a proven checkpoint lifecycle. Set `checkpointing=True` to run a
convenience stream with temporary managed checkpoint storage, which is removed
after native cleanup; checkpointed admission rules then apply. Any other value
raises `TypeError` with the message `checkpointing must be a bool or None` at
context entry, before compilation.

Ordinary iterables have best-effort delivery. Temporary checkpoints do not
provide durable restart or exactly-once processing. For a managed job with
native table connectors, await `program.start_stream_async(sources, sinks,
checkpoint_directory=root)`. For application-owned bindings, use
`Program.compile_stream`, `StreamingRunner`, and `ManagedCheckpointRuntime`.
Delivery depends on the capabilities of each route.
See [explicit connectors and recovery](streaming-guide.md#explicit-connectors-and-recovery).

## Stream sessions

`TableExpr.session(*, runtime=None, options=None, config=None, watermarks=None,
checkpoints=None, restore=False)` returns `StreamSession[pyarrow.Table]`.
`Program.session(*, runtime=None, options=None, config=None, watermarks=None,
checkpoints=None, restore=False)`
returns `StreamSession[dict[str, pyarrow.Table]]` and requires a stream-mode
Program. A session compiles one fresh native stream plan. Each ordinary call
runs synchronously on the calling thread, passes its batch and watermark through
every operator, and returns the rows emitted by that call. There is no source,
sink, job, progress driver, or async bridge. Use `stream` for async sources and
`StreamingRunner` for connectors and sink delivery contracts; see
[choose batch or stream](streaming-guide.md#choose-batch-or-stream). Run
[example 37](../../examples/37_stream_session.py) for ordered pushes, explicit
progress, and finalization in memory, followed by a durable checkpoint and
restore of buffered rows.

| Member                               | Contract                                                                    |
|--------------------------------------|-----------------------------------------------------------------------------|
| `push(inputs, /, *, watermark=None)` | Run one batch, then an optional completeness watermark; return emitted rows |
| `advance(watermark)`                 | Advance the input watermark without data; return the rows it closes         |
| `checkpoint() -> int`                | Persist durable state and return its epoch; managed storage required        |
| `finish()`                           | End the input, flush every operator, and finish the session                 |
| `close()`                            | Release native state without flushing; repeated calls do nothing            |
| `with ... as session`                | Context exit calls `close()`; rows that are still open are discarded        |

A table session's `push` takes one `pa.Table`, `pa.RecordBatch`, or table
`Batch`, and `watermark` is a timezone-aware `datetime` or `Watermark`. A
program session takes a mapping that contains exactly its one dynamic input by
logical name; its `watermark` may also be a one-entry mapping by that name.
Input data must have the declared exact Arrow schema; schema metadata is
normalized as for ordinary stream iterables. Each pushed batch is stamped like
a runner source batch, with the input binding ID, a sequence starting at 0, and
the original `Batch` attributes.

A table session returns one `pa.Table` per call: the emitted rows, or an empty
table with the declared output schema. A program session returns a dictionary
with every declared output name, empty tables included; aliases of one physical
output share one table. Rows keep emission order within each output; outputs
have no combined order. A call can emit no rows until progress closes them.

Construction, including `restore=True`, compiles and rejects a running event
loop with `RuntimeError`. A session admits one dynamic table input feeding
rolling `cf.ts` and cross-section `cf.cs` features, row-local expressions such
as `with_columns`, `select`, and `filter`, and `union_all`. Static parameters and native array
inputs to these table declarations raise `ValueError` before compilation.
Native admission rejects other
node kinds, including SQL, snapshot SQL, window, join, ASOF,
DISTINCT, ordering, and external-provider nodes, and outputs that request
ExactlyOnce delivery, with `ConfigError`; use `stream` or `StreamingRunner`
for those graphs. For ordered floating vectors, use the public
[`ArrayExpr.session`](../array-engine/python-api.md#native-array-sessions) entry point. Native admission and
call errors name the physical binding and node IDs of the compiled plan, which
can differ from logical declaration names. Python-side checks name logical
inputs.

`watermarks` accepts one policy or a mapping by logical dynamic input name, as
for `stream`. Each policy maps to caller-driven progress:

| Policy for the input                                  | Session progress                                                      |
|-------------------------------------------------------|-----------------------------------------------------------------------|
| `None`, with declared `event_time`                    | Ordered: `max(event_time) - 1 microsecond` after each push            |
| `None`, without `event_time`                          | Disabled: no watermark                                                |
| `SourceProvidedWatermarks()`                          | Explicit: only `watermark=` and `advance`                             |
| `BoundedOutOfOrderness(column, delay, emit_interval)` | `max(event_time) - delay` after each push; `emit_interval` is ignored |
| `DisabledWatermarks()`                                | Disabled: no watermark                                                |

Sessions have no idle timers: a policy with a non-`None` `idle_timeout` raises
`ValueError`. The ordered default requires non-null, nondecreasing event time
across rows and pushes, and rejects a push whose rows are at or before the
current watermark. An explicit `watermark=` declares the input complete up to
that time and combines with a generated watermark as their maximum. A
regressing watermark, or any explicit watermark under a disabled policy, raises
`ConfigError`; an equal watermark adds nothing. See
[session watermarks](streaming-guide.md#session-watermarks) for the complete
rules.

Under `SourceProvidedWatermarks` and `BoundedOutOfOrderness`, the session does
not check order, so late rows reach the operators and follow their late
policies. Rows dropped by `late_policy="drop"` are not observable: sessions
expose no `status()` or late-row metrics.

`config=None` uses `StreamRuntimeConfig()` unless `options.stream` supplies a
configuration. A session without managed storage keeps state in memory even
when `checkpointing=True`. Supplied configuration fields must still pass
validation. Pass `RunOptions(checkpoint_directory=path)` through `options`
or a `ManagedCheckpointRuntime` through `checkpoints` to enable durable v4
capture. Both require effective `checkpointing=True`. The default `None`
resolves to enabled, while `False` rejects storage. The adapter unwraps the
public storage wrapper at the native
boundary. Fresh durable construction rejects a lineage that already contains a
manifest. `restore=True` requires storage and selects the highest complete
session epoch after validating `job_kind="session"` and the plan recovery
fingerprint. Restore opens no connectors and replays no earlier input or output;
the caller resumes with later batches. For input names such as `__cf_cse_0`,
see [upgrading sessions with shared expressions](streaming-guide.md#upgrade-python-sessions-with-shared-expressions).

`checkpoint()` requires managed storage and an open, non-failed session. It
synchronously persists operator state plus the next input sequence and watermark
progress, publishes the v4 manifest, and returns the integer epoch. Checkpoint
timing fields do not schedule automatic session captures. A failure after
capture begins fails the live session; a manifest that already finished
publication remains available to restore.

Generated watermark state is restored with explicit units. Ordered inputs keep
the largest raw event time in its declared Arrow unit; the generator separately
persists its observed maximum and last emitted watermark as actual microseconds.
Seconds, milliseconds, microseconds and nanoseconds remain supported, including
negative values and empty or non-advancing pushes, across repeated checkpoints.
The observed maximum therefore returns at microsecond precision, which bounds a
nanosecond `max_out_of_orderness` supplied through the Rust API.

`config.edge_budget` bounds each input and internal message. The caller's
thread drains the session's queues without queue backpressure. A call can
queue and return multiple chunks, so its total memory use depends on the
emissions and operator working state as well as each message's size.

`push`, `advance`, `finish`, and `close` may run inside a running event loop.
They run the admitted operators on the calling thread with no I/O and no
cross-thread waits, so a large push blocks the loop for its duration.
`checkpoint()` performs blocking durable capture, rejects a running event loop
with `RuntimeError`, and has no async alternative. Native calls release the GIL.
A session runs one call at a time: a concurrent call from another thread, or a
re-entrant call from a UDF, raises `RuntimeError` naming the busy state.
`close()` during an in-flight call returns immediately; that call still returns
its rows or raises its own error, and later calls raise `RuntimeError` naming
the closed state.

| Condition                                                         | Exception                                                  | Session afterwards |
|-------------------------------------------------------------------|------------------------------------------------------------|--------------------|
| Input schema differs from the declaration                         | `ValueError`                                               | Usable             |
| Wrong input name, watermark type, or naive `datetime`             | `ValueError` or `TypeError`                                | Usable             |
| Regressing or disabled-policy watermark, ordered event-time error | `ConfigError`                                              | Usable             |
| Input batch above `config.edge_budget`                            | `ExecutionError`                                           | Usable             |
| Operator failure or panic during a call                           | Native error class, usually `ExecutionError`               | Failed             |
| Call on a failed, finished, closed, or busy session               | `RuntimeError`                                             | Unchanged          |
| Unsupported graph at construction                                 | `ConfigError`, or `ValueError` for static and array inputs | Not created        |
| Construction or restore inside a running event loop               | `RuntimeError`                                             | Not created        |
| Checkpoint inside a running event loop                            | `RuntimeError`                                             | Unchanged          |

A failed call discards rows that operators emitted earlier in that call. Later
calls on a failed session raise `RuntimeError` with the original message and
ask for a new session; calls after `finish()` raise `RuntimeError` naming the
finished state. Session errors are ordinary native errors, like collection
errors. They are not redacted the way payload-safe `StreamingRuntimeError`
values are, because the caller is in-process and owns the data.

## LateOutputs and local late policy

`cf.with_late_output(value: TableExpr, /, *, allowed_lateness_micros: int = 0)
-> LateOutputs` declares paired normal and diagnostic outputs.
`LateOutputs` is frozen; its `output: TableExpr` and `late: TableExpr`
share one native state owner. Allowed lateness must be an exact Python
`int` in `0 <= L < 2**64`; booleans are rejected. Native closing-time
arithmetic must also fit the event-time range.

Consume both references explicitly in one Program, directly or through
supported transforms. Omitting either yields `unconsumed_output`.
One `Program.stream` iterator drains both names; opening independent streams
for the two references is not a paired execution. Use the complete
[late-row example](streaming-guide.md#route-late-rows) for the checked
`normal=[20.0]`, `late=[10.0]` result with explicit
`SourceProvidedWatermarks`.

The declaration accepts one current rolling or cross-section `with_columns`
or `filter` stage. Stateful operands must be existing columns of that input;
name row-local precomputation before declaring the stage. Nested stateful
operands, mixed state families, incompatible cross-section groups, and an
already-stateful input fail with `ambiguous_late_stage`. Batch compilation
and collection fail with `unsupported_mode`. Missing outputs and invalid
graphs fail before Source opening.

The marker's SideOutput policy and `allowed_lateness_micros` apply locally.
The `late_policy="error"`/`"drop"` and lateness arguments on
`Program.compile_stream` and `to_project` configure unmarked stages;
there is no global `"side_output"` value. The marker and its settings remain
part of declaration identity and exported native configuration.

The late schema is the full stage input plus nine non-null `_cf_late_*`
diagnostics. It has a distinct row lineage and no temporal ordering; it can
feed only built-in single-input expressions or SQL before a Sink.
Read the [late-row guide](streaming-guide.md#route-late-rows) for exact fields,
closing-coordinate equality, control messages, resource/failure boundaries,
and persistent recovery. The example's logical `normal`/`late` names map
to physical `normal.output`/`late.output` Sink bindings; inspect
`plan.sink_binding_ids` when using explicit runners or exported projects.

## Bounded backward ASOF Join

`cf.table.asof_join` and `TableExpr.asof_join` declare a
bounded backward match for both batch and stream execution. Call `.collect()`
with complete inputs or `.stream()` with continuous inputs. Both methods
require `tolerance=timedelta(...)` and
`limits=AsofStateLimits(max_state_rows, max_state_bytes)`, with optional
`keys`, `late_policy`, and `prefixes`. Time/sequence come from input temporal
metadata, and omitted keys use each input's entity keys.

The operator chooses at most one historical right row per accepted left row
and preserves unmatched left rows with nullable right fields. Equal-time ties
use a typed sequence order. During streaming, both input watermarks must
strictly pass the left time, or the corresponding input must end, before the
operator emits the final result.
Run [example 35](../../examples/35_stream_asof_join.py) and read the
[ASOF guide](asof-join-guide.md) for exact types, inclusive tolerance, late and
duplicate rules, composition, bounded resources, status, and delivery.

The immutable root exports `AsofJoinSide(keys, event_time, sequence_by, prefix)`
and `AsofJoinSpec(left, right, tolerance, limits, late_policy="error")` support
explicit graph declarations. The advanced method is
`PipelineBuilder.asof_join(name, *, left_schema, right_schema, spec)`, with
`ArrowFieldSpec` sequences for the two schemas. The expression methods, the
builder method, and `ASOF_JOIN(...)` in SQL all use the same native operator.
Batch execution admits both complete inputs before finalization and keeps each
execution independent. See the
[finite ASOF example](../../examples/finite_asof_join.py).

## Choosing an integration API

Use root `calc_flow` expressions, SQL, `pipe`, collection, streams, and stream
sessions for application calculations. Use the explicit controls below for
operational needs:

| Need                                     | Interface                                                      |
|------------------------------------------|----------------------------------------------------------------|
| Plan state and execution diagnostics     | `Program.compile_batch`, `BatchExecutionPlan`, and `RunResult` |
| Typed runtime UDF or provider selection  | `Runtime` registrations and explicitly selected builder nodes  |
| Managed job with native table connectors | `Program.start_stream_async`                                   |
| Runner recovery or transactional sinks   | `Program.compile_stream`, explicit bindings, and managed state |
| Native graph construction and inspection | `PipelineBuilder`, ports, and validated `ProjectDocument`      |

These expose the same native graph and runtime. They do not introduce a table
backend selector or serialize arbitrary Python execution.

## Table batches and builder

This advanced interface exposes graph nodes, ports, and execution diagnostics.
Use the expression and collection methods above for ordinary calculations.

```python
import pyarrow as pa

from calc_flow import Batch, PipelineBuilder

batch = Batch.from_pyarrow(pa.table({"a": [1, 3], "b": [2, 4]}))
builder = PipelineBuilder("totals")
configured = builder.expression("calculate", "total = a + b")
plan = configured.compile_batch()
result = plan.execute({"input": batch})

assert builder.project["graph"]["nodes"] == []
assert result.outputs["output"].to_pyarrow()["total"].to_pylist() == [3, 7]
```

Builder methods return new values. `Batch.from_pyarrow` and every runner/plan
boundary treat caller inputs as read-only. Result mappings and metadata are
defensive copies.

`Batch.from_pyarrow` accepts a PyArrow `Table`, `RecordBatch`, or
`RecordBatchReader`, as well as any object implementing
`__arrow_c_stream__`. It resolves the capsule exporter once per call when
available. Older PyArrow objects use the Arrow C Data or Stream interface.
A failure while reading batches raises `TypeError`. A failure raised directly
by the exporter propagates to the caller. Schema and nested field metadata
preserve non-UTF-8 keys and values through the native roundtrip.

`Batch.to_pyarrow()` shares read-only buffers and preserves schema metadata
and record-batch boundaries. Its Arrow stream holds the immutable table
and supplies each record as the reader requests it. The call returns a
complete, independent table through the current PyArrow constructor or,
on older releases, a PyArrow reader.
Reading `RunResult.outputs` copies the output mapping without copying
unrelated query metrics and run metadata.

An expression node accepts exactly one calculation expression or a non-empty
`select` projection; `filter` may accompany either mode. Connect nodes with
`connect(source_node, target_node, *, source_port="output", target_port="input")`.

## Multi-input SQL

This complete [02_sql_join.py](../../examples/02_sql_join.py) example composes a
named SQL join and a Python column transform:

```python
"""Compose named SQL inputs and ordinary Python expression transforms."""

from __future__ import annotations

import pyarrow as pa

import calc_flow as cf


def main() -> None:
    orders = pa.table({"order_id": [1, 2, 3], "amount": [75, 120, 40]})
    fees = pa.table({"order_id": [1, 2, 3], "fee": [5, 12, 4]})
    joined = cf.sql(
        "SELECT o.order_id, o.amount - f.fee AS net "
        "FROM o JOIN f ON o.order_id = f.order_id ORDER BY o.order_id",
        o=cf.table_input("orders", schema=orders.schema),
        f=cf.table_input("fees", schema=fees.schema),
    )
    output = joined.pipe(lambda t: t.select("order_id", doubled=t["net"] * 2))
    result = output.collect({"orders": orders, "fees": fees})
    expected = {"order_id": [1, 2, 3], "doubled": [140, 216, 72]}
    if result.to_pydict() != expected:
        raise RuntimeError(f"unexpected SQL join result: {result.to_pydict()}")
    print(result.to_pydict())


if __name__ == "__main__":
    main()
```

`Batch.from_pyarrow(table, active_entities=n)` (and `Batch.from_array`) records
a trusted positive active-entity count under
`calc_flow.datafusion.active_entities` for `auto` partition selection. Zero or a
conflicting existing value is rejected. This is the supported way to make
single-input batch graphs eligible for entity-aware automatic parallelism.
See [SQL and DataFusion performance](sql-datafusion-performance.md).

The SQL aliases `o` and `f` name the declarations inside the query; collection
binds data by logical input names `orders` and `fees`. The final doubled values
are `[140, 216, 72]`. Only one read-only DataFusion `SELECT` or CTE is accepted;
DDL, DML, utility commands, and multiple statements fail validation.

Finite queries can use DataFusion's `ASOF JOIN` with `MATCH_CONDITION`.
The `asof_join` expression API and `ASOF_JOIN(...)` SQL syntax use Calc
Flow's bounded backward ASOF operator in either execution mode. See the syntax
and matching rules in the
[ASOF guide](asof-join-guide.md#datafusion-asof-in-batch-sql).

Use the immutable builder method to select parallelism and diagnostic controls:

```python
builder = PipelineBuilder("parallel-sql").with_datafusion_config(
    parallelism_mode="auto",
    max_partitions=16,
    min_rows_per_partition=65_536,
    small_rows_threshold=10_001,
    enable_rolling_rewrite=True,
    collect_diagnostics=True,
)
```

For batch graphs containing multi-input SQL, auto mode chooses one run-scoped
partition budget from total external table rows and host capacity before the
first node executes. Other graphs and runtimes require trusted
`calc_flow.datafusion.active_entities` batch metadata and otherwise use p1.
Both policies avoid scanning rows. `parallelism_mode="auto_rows"` additionally
uses input rows when no trusted active-entity metadata is supplied; entity
statistics, when present, only lower the row-based request. `auto_plan` instead
pins a batch graph to p1 only when every node is a proven simple row-local SQL
projection; other graphs use the row-based policy. Fixed p1 remains the default.
See [SQL and DataFusion performance controls](sql-datafusion-performance.md)
for all fields, telemetry, evidence gates, and rollback steps.

## Trusted Python scalar UDFs

```python
import pyarrow as pa
import pyarrow.compute as pc

from calc_flow import PipelineBuilder, Runtime

runtime = Runtime()


def double_amount(amount: pa.Array) -> pa.Array:
    return pc.multiply(amount, 2)


runtime.register_scalar_udf(
    provider="python",
    name="double_amount",
    version="1",
    input_types=("int64",),
    return_type="int64",
    volatility="immutable",
    function=double_amount,
)
plan = (
    PipelineBuilder("registered-udf")
    .expression(
        "calculate",
        "total = double_amount(amount)",
        udfs=(("python", "double_amount", "1"),),
    )
    .compile_batch(runtime)
)
```

Callbacks are trusted application code, vectorized over PyArrow arrays, and
never serialized. Registration and execution enforce exact Arrow types,
result length/type, and explicit node references. The full version is
[`examples/03_registered_udf.py`](../../examples/03_registered_udf.py).

## Streaming runner

Use this explicit interface for durable recovery, transactional sinks, native
Batch metadata, and operational controls. For ordinary async iteration, use
[streaming results](#streaming-results).

`Program.compile_stream()` returns a distinct `StreamExecutionPlan` from
expression declarations. `PipelineBuilder.compile_stream()` is the explicit
graph alternative. Bind the physical `source_binding_ids`, `static_input_ids`,
and `sink_binding_ids`; these explicit runner bindings are physical names.
The convenience `stream` methods translate logical declaration names.
The plan records immutable source/sink binding IDs and optional per-output
`StreamRequirements`; it cannot execute as a batch plan. A
`StreamingRunner` owns that plan, all connector bindings, and the optional
runtime configuration and checkpoint storage. The runner
resolves `StreamRuntimeConfig.checkpointing=None` to checkpointing on, so a
graph-only plan requires `RunOptions(checkpoint_directory=path)` or an
explicit `ManagedCheckpointRuntime` unless checkpointing is disabled. To
disable it, set `StreamRuntimeConfig(checkpointing=False)` and omit both
storage arguments.

The explicit graph form is:

```python
plan = PipelineBuilder("orders").expression("total", "total = a + b").compile_stream()
runner = StreamingRunner(
    plan,
    {"input": SourceBinding(source, watermark_policy=DisabledWatermarks())},
    {"output": [SinkBinding.ordinary("archive", sink)]},
    ManagedCheckpointRuntime(".calc-flow-continuous"),
)
job = runner.start()
print(job.status())
outcome = job.wait()
```

Inside an active event loop, await `runner.start_async()` and
`job.wait_async()`. Read `job.status()` directly in either case.

For eligible tumbling windows, pass `window_key_sharding=True` to the
runner to opt into [four-way key sharding](streaming-guide.md#opt-in-to-window-key-sharding).
The default is `False`.

The keyword-only argument `static_inputs: Mapping[str, Batch] | None = None`
supplies the immutable per-job side values a plan declares. `None` normalizes
to an empty mapping. Non-`str` keys or non-`Batch` values raise `TypeError` before native
construction, and the mapping is defensively copied. Project-backed plans
own their source/sink bindings, runtime configuration, and checkpoint storage.
Pass the plan and any `static_inputs` it requires. Runtime and storage
overrides via legacy arguments or `RunOptions` raise `TypeError`.
`plan.static_input_ids` returns the declared names as a sorted tuple
and `plan.source_binding_ids` excludes them. The values are validated,
latched, and digested exactly once inside `start_async`/`start`, before any
source or connector lifecycle runs; restarts that supply different values are
rejected against the recorded digest before sources open. The full per-job
semantics, digest contract, and recovery behavior are in
[static inputs](streaming-guide.md#static-inputs).

Before startup, a managed runner can check a stable offline checkpoint
without opening connectors or writing state. Await
`runner.preflight_checkpoint_async(root)` to verify identity and object
integrity. To also decode supported operator state, use
`report = await runner.validate_operator_state_async(root)` and inspect each
entry in `report.operators`. A report can contain `failed` or `not_covered`
entries. Both checks leave the runner available for startup.
See [rehearsing a checkpoint upgrade](streaming-guide.md#rehearse-a-checkpoint-upgrade).

A bounded event-time Join is declared on the builder with
`stream_join(name, *, left_schema, right_schema, left_keys, right_keys,
left_event_time, right_event_time, bounds, limits, join_type="inner",
left_prefix="left", right_prefix="right")`. Input schemas are
`ArrowFieldSpec` sequences. `bounds` and `limits` take `JoinTimeBounds` and
`JoinStateLimits`, respectively. The supported join types are `inner`,
`left_semi`, and `left_anti`. See the
[bounded event-time join](streaming-guide.md#bounded-event-time-join) guide.

Source `open`, `next`, and `close` and every sink lifecycle method must be
declared with `async def`; binding construction rejects invalid method shapes
without invoking the connector. `start_async()` consumes its runner exactly
once. Jobs expose async checkpoint, shutdown, cancel, and wait operations plus
guarded blocking forms for callers outside an event loop. Cancelling a
`wait_async()` observer leaves the job running; explicit cancellation uses
`cancel_async()`.

Blocking `start()` creates a dedicated event-loop thread and keeps it for the
job's async connectors. Later blocking job operations run on that owning loop;
terminal async operations called from another event loop are marshalled back
to it. Blocking or async `shutdown`, `cancel`, and `wait` release connector
roots and stop and join the thread after the native terminal outcome. Dropping
the last job owner schedules cancellation and settlement on the owning loop,
then reclaims the thread. Cancelling an async terminal observer before native
termination leaves cleanup running to convergence, so observer cancellation
does not strand the loop thread. If the native terminal outcome has already
linearized and cancellation arrives during thread cleanup, that outcome wins
and cleanup still completes.

`Cursor` payloads, capability/config mappings, pre-commit values, recovery
values, status, and outcomes cross the boundary as defensive copies.
`Cursor.payload` and `SinkRecovery.pre_commit` are read-only mappings. Reading
nested dicts or lists returns independent, mutable copies, including through
mapping views, `copy()`, and `dict(mapping)`; changing a copy leaves the owned
position or evidence unchanged. Use `json.dumps(dict(mapping))` to serialize it.
Status and outcomes are typed: `job.status()` returns a `JobStatus` mapping that
includes `stream_joins`, a per-node mapping of `StreamJoinStatus` values with
`StreamJoinSideStatus` per side. The mapping is empty when the graph has no
bounded event-time Join node.
Each side includes its last accepted `watermark_micros: int | None`, `idle`,
and `ended`. A non-terminal managed restart publishes restored progress at
running startup; terminal-manifest recovery does not restore these observations.
Idle preserves the watermark and is distinct from permanent end-of-input.
The separate `stream_asof_joins` mapping contains `StreamAsofJoinStatus` with
`StreamAsofJoinSideStatus` per side, retaining exact Python integer counters and
watermark microseconds. See [ASOF status](asof-join-guide.md#recovery-status-and-delivery).
Managed checkpoint recovery reopens a live replayable source with a cursor
bound to the exact source-map key. A terminal manifest instead returns
completed without reopening ended sources or duplicating final output. See
[`04_continuous_runtime.py`](../../examples/04_continuous_runtime.py),
[`08_streaming_recovery.py`](../../examples/08_streaming_recovery.py), and the
[continuous streaming guide](streaming-guide.md).
