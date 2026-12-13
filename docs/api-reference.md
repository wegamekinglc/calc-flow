# Calc Flow API reference

[Documentation](README.md) / 3.1 API reference

Python is the application API. Rust implements the internal runtime and exposes
extension interfaces.

This reference describes the current checkout. Published package versions can lag
the checkout. Even though the releases and this checkout both report
`2026.12.5`, the following APIs require a source build.

- In Python, [build from source](getting-started.md#build-and-install-from-source)
  for `cf.io`, `BatchConnectorPlan`, `Program.start_stream_async`,
  `ArrayExpr.session`, and `cf.aligned_snapshot_sql`.
- In Rust, use the [current workspace](../crates/calc-flow/README.md#use-the-current-source-checkout)
  for `BatchConnectorPlan`, `compile_batch_connector_project`,
  `validate_batch_connector_project`, and `SnapshotSqlOperator::new_aligned`.
- Both languages require the current source for
  [Window key sharding](table-engine/streaming-guide.md#opt-in-to-window-key-sharding)
  and [offline operator validation](table-engine/streaming-guide.md#rehearse-a-checkpoint-upgrade).

For the published packages below, see
[Python installation](getting-started.md#install-published-packages) and
[Rust installation](../crates/calc-flow/README.md#install).

| Surface    | Package or path                | Purpose                                    |
|------------|--------------------------------|--------------------------------------------|
| Python API | `calc-flow-python==2026.12.5`  | Expressions, Arrow execution, integrations |
| Rust core  | `calc-flow = "2026.12.5"`      | Internal runtime and extension contracts   |

For examples and lifecycle detail, see the [executable example guide](examples.md),
[Rust runtime reference](rust-api.md), [Python API](python-api.md), and
[continuous streaming guide](table-engine/streaming-guide.md).

On this page:

- [Examples](#examples)
- [Python package](#python-package)
- [Rust modules and exports](#rust-modules-and-exports)
- [Error categories](#error-categories)
- [Version and compatibility](#version-and-compatibility)

## Examples

Minimal end-to-end calculation (Python):

```python
import pyarrow as pa
import calc_flow as cf

data = pa.table({"a": [1, 3], "b": [2, 4]})
result = cf.compute(data, lambda t: t.select(total=t["a"] + t["b"]))
assert result.to_pydict() == {"total": [3, 7]}
```

The runnable inventories cover both surfaces; the SQL examples share a dataset:

- Python: [`examples/README.md`](../examples/README.md) — expression pipeline,
  SQL join, registered UDF, continuous execution and recovery, async batch
  execution, and NumPy arrays plus NumPy/JAX `pyarrow.Table` matrix multiplication.
- Rust: [`crates/calc-flow/examples/README.md`](../crates/calc-flow/examples/README.md)
  — native counterparts for the numbered Python scripts, including connectors,
  financial features, recovery, windows, arrays, and account valuation.

Run the user examples that need no external service with
`JAX_PLATFORMS=cpu uv run --no-sync python scripts/run_examples.py`.
To include the service-backed connector read/write examples, prepare the
optional native features, source data, and empty sink destinations from the
[connector overview](table-engine/connectors/README.md), then add `--include-services`.

## Python package

Import the main surface from `calc_flow`.

### Expressions and Arrow execution

Prefer `import calc_flow as cf`.
`compute(data, build, /, *, runtime=None, options=None)` returns an Arrow table;
`compute_async(data, build, /, *, runtime=None, options=None)` returns its
awaitable. Inputs are Arrow tables, record batches, or table `Batch` values.
The synchronous builder receives a typed `TableExpr` once, with the supported
Arrow schema inferred from data.

The inferred input has no ordering. Temporal calculations declare ordering on
`table_input` and execute through `collect` or `collect_async`; see
[temporal ordering](table-engine/python-api.md#temporal-ordering).

`TableExpr` provides indexing, overloaded column operators, append-only
`with_columns`, `select`, `filter`, `sql`, `changelog_sql`, `pipe`, collection,
and `stream`.
`Program(name, /, *, mode, inputs=None, outputs=())` accepts an output mapping,
automatically discovers omitted roots, collects by logical name, and exports
strict native projects with `to_project`. Runtime arguments are optional;
provider registrations require the explicitly selected runtime.
Pass exactly one of `mode="batch"|"stream"` or legacy
`engine="sql"|"streaming"` at construction; there is no default. Immutable
declaration updates preserve that choice. `Program.execute(inputs)` uses the
selected lifecycle. The same declaration graph has the same fingerprint in both
modes; `for_mode` creates an independent declaration wrapper for another mode.
`collect`, `collect_async`, and `stream` reject the opposite mode.
Explicit opposite modes in `analyze` and `explain` provide diagnostics only;
compilation, project export, and execution use the Program's mode.

See the [Python contracts](table-engine/python-api.md#compute-arrow-data) for exact
signatures, supported schema/name restrictions, async ownership, independent
collection state, streaming ownership, and logical versus physical bindings.

### SQL, pipelines, and streaming results

| Entry point                                                     | Contract                                                             |
|-----------------------------------------------------------------|----------------------------------------------------------------------|
| `sql(query, /, **tables)`                                       | Lazy `TableExpr`; explicit aliases mapped to table declarations      |
| `changelog_sql(query, /, **tables)`                             | Compact single-alias stream aggregate with `_cf_op` changes          |
| `snapshot_sql(query, /, **tables)`                              | Stream-only query over complete latest replacement relations         |
| `aligned_snapshot_sql(query, /, **tables)`                      | Stream-only query over complete relations with a shared `cut_id`     |
| `TableExpr.sql(query, /)`                                       | Single-table SQL with the local alias `input`                        |
| `TableExpr.changelog_sql(query, /)`                             | Single-table changelog SQL with local alias `input`                  |
| `Expr.pipe(function, /, *args, **kwargs)`                       | Call the synchronous builder once and preserve its return type       |
| `TableExpr.stream(inputs, /, *, options=None, ...)`             | `StreamResults[pyarrow.Table]`                                       |
| `Program.stream(inputs, /, *, options=None, ...)`               | `StreamResults[StreamOutput]`; logical input mapping required        |
| `TableExpr.session(*, options=None, ...)`                       | `StreamSession[pyarrow.Table]`                                       |
| `Program.session(*, options=None, ...)`                         | `StreamSession[dict[str, pyarrow.Table]]`; stream mode required      |
| `Program(name, mode=...)`                                       | Require `"batch"` or `"stream"`; legacy engine is an exclusive alias |
| `Program.execute(inputs, /, *, ...)`                            | SQL: named Arrow tables; streaming: owned named events               |
| `StreamOutput.name` / `.table`                                  | Immutable named Arrow output event                                   |
| `StreamResults` async context / iteration / `aclose()` / `.job` | One native job, one consumer, bounded output and owned cleanup       |
| `StreamSession.push` / `.advance` / `.finish`                   | Return emitted rows synchronously on the caller's thread             |
| `StreamSession.close()`                                         | Release session state without flushing and return `None`             |
| `StreamSession` context manager                                 | Enter with the session and close it on exit                          |
| `StreamSession.checkpoint() -> int`                             | Synchronously capture durable state; managed storage required        |

SQL schema planning reads declarations, not data. Batch SQL accepts multiple
aliases; append stream SQL accepts one alias or the exact-schema
[UNION ALL subset](table-engine/relational-frontends.md#same-schema-union). Ordinary aggregates and `GROUP BY`
emit full cumulative snapshots after each batch by default. `changelog_sql`
requires one compact single-alias stream aggregate and instead emits full-row
retract/upsert changes with non-null Utf8 `_cf_op`; see
[changelog aggregate output](table-engine/streaming-guide.md#changelog-aggregate-output).
Eligible aggregate queries update compact state; unsupported shapes rerun over
retained input unless compact execution is explicitly required. Other append
SQL executes per batch. `snapshot_sql` supports multiple aliases, waits for all
relations to initialize, then emits a complete result after each replacement.
Its outputs currently connect directly to sinks and reject ExactlyOnce. See
[snapshot SQL](table-engine/streaming-guide.md#complete-replacement-snapshot-sql) for the
whole-message, state-budget, and recovery contracts.
Use [version-aligned snapshot SQL](table-engine/streaming-guide.md#version-aligned-snapshot-sql)
when the query must wait for every alias to supply the same application version.
SQL output does not inherit temporal ordering. Row-local expressions after
ordinary `sql` stages and rolling before those stages are supported.
A deterministic single-input row-local SQL stage can feed a fixed UTC event
window when it passes through or renames the time column. `Program.collect`
returns tables. The array engine has two blocking batch paths. For one
native result, use [`ArrayExpr.collect_array`](array-engine/python-api.md#native-arrayexpr-declarations-and-collection).
For named results from a pure native batch graph, use
[`Program.prepare_arrays` or `Program.collect_arrays`](array-engine/python-api.md#prepared-native-array-graphs).

`stream` requires `async with` and `async for`. It preserves state across batches
and binds inputs by logical declaration name. Event-time iterables default to
validated nondecreasing arrival times and native watermark generation, so rolling
results can arrive before EOF. `watermarks` selects existing policies for one
dynamic input or a mapping by logical name; it cannot override `SourceBinding`.
Row-local stages without event time process each batch independently.
Ordinary iterables have best-effort delivery without replay; convenience
streams default to checkpointing off. Set
`options=RunOptions(stream=StreamRuntimeConfig(checkpointing=True))` or pass the
same runtime config as `config=` for temporary checkpoints. Explicit bindings
and managed state provide the separate durable-recovery path. Multi-output streams yield named
events rather than synchronized dictionaries. See [Python contracts](table-engine/python-api.md#streaming-results)
and the [streaming guide](table-engine/streaming-guide.md).

`session` compiles once and returns a `StreamSession` whose `push`, `advance`,
and `finish` run synchronously on the calling thread and return the emitted
rows: one Arrow table for `TableExpr.session`, or every declared output name
for `Program.session`. It admits one dynamic table input feeding rolling,
row-local expression, and union stages. A session defaults to in-memory state.
Use `RunOptions(checkpoint_directory=path)` or pass a
`ManagedCheckpointRuntime` through `checkpoints=` for durable v4 capture.
`restore=True` selects its highest complete session epoch, and
`StreamSession.checkpoint() -> int` captures state synchronously. Sessions have
no queue backpressure. Existing `push`, `advance`, `finish`, and `close` calls
may run inside an event loop; construction, restore, and checkpoint reject one,
and checkpoint has no async alternative. Lifecycle errors raise `RuntimeError`.
See [table sessions](table-engine/python-api.md#stream-sessions). For an ordered native
floating vector, [`ArrayExpr.session`](array-engine/python-api.md#native-array-sessions)
returns an `ArrayStreamSession` whose `push` returns a `NativeArray`.

### Bounded backward ASOF Join

`cf.table.asof_join` and `TableExpr.asof_join` declare a bounded backward match
in batch or stream mode with required `tolerance` and `limits` and optional
`keys`, `late_policy`, and `prefixes`. Exact non-null event time and sequence
are inherited from each operand. The result preserves every accepted left row
and makes right fields nullable. In stream mode, final output waits for strict
progress on both inputs. See the
[Python entry points](table-engine/python-api.md#bounded-backward-asof-join) and
[ASOF contract](table-engine/asof-join-guide.md).

### Batch

| Member                                                              | Contract                                                  |
|---------------------------------------------------------------------|-----------------------------------------------------------|
| `Batch.from_pyarrow(table, metadata=None, *, active_entities=None)` | Own an Arrow C Stream as an immutable table batch         |
| `Batch.from_array(array, *, backend, ...)`                          | Wrap a native array or an external provider payload       |
| `to_pyarrow()`                                                      | Return the table payload or reject a non-table batch      |
| `array` / `backend`                                                 | Return the array or backend, or reject a table batch      |
| `kind` / `num_rows` / `metadata`                                    | Return defensive batch observations                       |

### Graph and execution

`PipelineBuilder(name)` supports:

- `expression(name, expression, *, select=(), filter=None, udfs=())`;
- `sql(name, query, *, aliases=("input",), udfs=())`;
- `external(node_id, provider, name, version, options)`;
- `table_matmul(node_id, *, backend: Literal["numpy", "jax"],
  columns: Sequence[str])`;
- `stream_join(name, *, left_schema, right_schema, left_keys, right_keys,
  left_event_time, right_event_time, bounds, limits, join_type="inner",
  left_prefix="left", right_prefix="right")` supports `inner`, `left_semi`,
  and `left_anti` joins.
- `asof_join(name, *, left_schema, right_schema, spec)` with immutable
  `AsofJoinSpec`, `AsofJoinSide`, and `AsofStateLimits`;
- `connect(source_node, target_node, *, source_port="output",
  target_port="input")`;
- `compile_batch(runtime=None) -> BatchExecutionPlan`;
- `compile_stream(*, requirements=None, runtime=None) -> StreamExecutionPlan`.

`BatchExecutionPlan` (also exported as `ExecutionPlan`) exposes immutable
`name` and `fingerprint`. `execute(inputs, *, options=None)` is blocking and
rejects a running event loop before validating inputs or options;
`execute_async(inputs, *, options=None)` is the asynchronous form. In both
signatures, `options` is keyword-only and `None` preserves the existing
default execution behavior. `snapshot[_async]`, `restore[_async]`, and
`reset[_async]` provide the batch-plan state lifecycle.

`StreamExecutionPlan` exposes immutable `name`, `fingerprint`, `requirements`,
`source_binding_ids`, `static_input_ids`, and `sink_binding_ids`; it is
consumed by `StreamingRunner` rather than executed directly.

`RunResult` exposes defensive `outputs`, `metadata`, `node_timings`, and
`datafusion_metrics` values. Each DataFusion metric keeps the aggregate
`planning_ns` and `execution_ns` values and also exposes
`sql_parse_ns`, `logical_planning_ns`, `physical_planning_ns`,
`physical_planning_count`, `stream_open_ns`, and `collect_ns`. The aggregate
planning duration is the saturating sum of its three planning stages, while
the aggregate execution duration is the saturating sum of stream opening and
collection. Built-in SQL and expression nodes parse their query once when the
operator is built, so their `sql_parse_ns` is `0`. Calc Flow executes the
recorded physical plan directly, so a freshly planned query reports
`physical_planning_count == 1`. A runtime that repeats one single-table query
built only from projections, filters, and immutable functions over the same
alias and exact schema, such as a stream SQL or expression node, rebinds the
recorded plan to the new rows. That query reports
`physical_planning_count == 0`, zero logical-planning, input-adapter, and
table-registration time, empty rolling-rewrite audit fields, and the recorded
plan text.

`ExecutionOptions` and `ProviderContext` are frozen native classes exported
from the package root. The `ExecutionOptions(settings={}, deadline=None)`
constructor accepts its two arguments positionally or by keyword; this is
separate from the keyword-only `options=` plan parameter. An omitted settings
argument or explicit `settings=None` creates an empty mapping. Every object
position may use a `collections.abc.Mapping`; Calc Flow calls its `items()`
once, consumes that iterator once, and copies it to a built-in `dict`. Mapping
subclasses are accepted, while sequence containers must be exact built-in
`list` values. Keys and scalar leaves must be exact built-in `str`, `None`,
`bool`, `int`, or finite `float` values. Integers must be in the inclusive
range `-2**63 .. 2**64 - 1`. Duplicate or surrogate-containing keys/strings,
cycles, unsupported subclasses, and values deeper than 32 are rejected with
stable redacted paths.

Construction deep-copies the complete accepted graph, including shared nested
aliases, and neither retains nor mutates caller containers. Every
`options.settings` read returns another deep `dict`/`list` copy. Exceptions
from caller mappings are replaced without retaining their value, type,
message, or traceback. `deadline` accepts `None` or any valid timezone-aware
`datetime`. Accepted offsets are normalized to `datetime.timezone.utc` without losing
microseconds; naive, invalid, and out-of-range UTC conversions are rejected
with fixed redacted errors.

An already expired or crossed deadline raises `calc_flow.CancelledError`
after transactional rollback. Cancelling a still-pending Python task returned
by `execute_async` instead raises `asyncio.CancelledError`; if native
execution is terminal when the cancellation handler starts, its result or
exception wins. Otherwise one native cancellation request wins, even if the
Python task is cancelled repeatedly while cleanup is held. After that
request, cancellation keeps precedence: a native failure observed during the
drain is retrieved and discarded, never re-raised over the caller's
`asyncio.CancelledError`. Awaited task
cancellation waits for the native operation and its cleanup, so no run-owned
work continues detached and the plan recovers before its next public
operation.

Both deadline and task cancellation are cooperative at safe execution
boundaries. They do not preempt a Python callback, DataFusion query, or other
non-cooperative operation already in progress; cleanup continues after that
operation yields. Every execution receives independent native cancellation
state, but the public Python API does not expose the native cancellation
token.

An absolute deadline continues to elapse while a run waits behind another
execution of the same plan. Cancelling such a queued run does not cancel the
active run or create partial plan state. Once a deadline or accepted task
cancellation is observed at a post-provider boundary, cancellation wins over
a provider error from that operation; recovery, input, snapshot, and
transaction-marker failures that occur before the first deadline check retain
their existing precedence.

### Runtime and UDFs

`Runtime` compiles strict project JSON, reports validation results, registers
trusted providers/scalar UDFs, returns the UDF catalog, and
exposes an immutable runtime-session capability snapshot through
`capabilities()`.
`register_scalar_udf` requires provider/name/version, exact input type names,
return type, volatility, and a vectorized callable.
`register_kafka_decoder` requires a name/version identity and a callable that
takes one Kafka payload as `bytes` and returns a `pyarrow.RecordBatch` or
`pyarrow.Table`; custom Kafka sources select the decoder through the
`decoder` option identity.
`register_mapping_provider(provider, name, version, callback, *, input_ports,
output_ports, options_schema=None, accepts_context=False)` registers a trusted
provider that maps named input Ports to named output Ports. Each port is a
`(port_name, batch_kind)` pair whose kind is `table` or `array`; both port
sequences are copied, and the callback returns a mapping from output port
name to `Batch`.

`registration_snapshot()` returns the runtime's successful trusted
registrations as records, oldest first, and
`capability_registration_snapshot()` returns `capabilities()` and those
records as one consistent pair. Records are trusted process-local values that
hold the registered callables; `capabilities()` is the data-only view. The
record keys, copy guarantees, and replay rules are in the
[Python API guide](python-api.md#trusted-registration-records).

`register_provider` and `register_mapping_provider` accept keyword-only
`accepts_context=False`. A single provider registered with `register_provider`
receives one `Batch` as its first argument: `(batch, options)` by default or
`(batch, options, context)` when opted in. A mapping provider registered with
`register_mapping_provider` receives a named input mapping:
`(inputs, options)` or `(inputs, options, context)`. The frozen,
engine-created `ProviderContext` exposes the authoritative run `settings` and
normalized `deadline`; each settings read is a fresh deep copy. This run
context is separate from the compile-time provider `options` mapping. Calc
Flow does not inspect callback signatures or retry a call with another arity.
The false flag selects the two-argument ABI; true selects the three-argument ABI.
Execution settings and deadlines are per-run values; provider-context opt-in
belongs to the runtime registration. They are not serialized into project or
checkpoint payloads.

Capability schema version 5 contains only frozen data:
`RuntimeSessionScope`, `OperatorCapability`, `UdfCapability`,
`ProviderCapability`, `ProviderPort`, `ProviderOptionsSchema`,
`ProviderOption`, `CapabilityRule`, `ProviderArrayRules`, `ConnectorCapability`,
and `ConnectorCapabilities`. The snapshot includes compiled-in connector
identities, formats, options, and transport capabilities. Operator and
provider entries carry the lifecycle vocabulary — modes, finality,
statefulness, micro-batch invariance, watermark requirement, checkpoint
support and state version, determinism, and replay safety — plus the operator and provider
`state_layouts` inventory, validated
fail-closed against closed vocabularies; see the
[Python API guide](python-api.md) for the full contract. Its session ID is
stable for one `Runtime`; its revision advances once for each successful
registry entry. Failed duplicates do not advance it, while the three-entry
NumPy and JAX helpers can expose a real partial success. Snapshots already
returned to callers do not change when later registrations advance the
revision. The records returned by `capability_registration_snapshot()` are
the registrations its capabilities describe. Compare revisions for equality
only. An equal session ID and revision do not imply equal provider lifecycle
fields: the stream-proof step of the NumPy and JAX helpers updates an
existing registration without advancing the revision.

`calc_flow.array.register_native(runtime)` atomically adds three
`native_provider` records without Python callbacks. The batch factory
`native:array_expr@1` and the batch and stream bridge `native:table_array@1`
derive port names from validated options. The stateful stream factory
`native:array_sequence@1` has fixed input and output ports. Rust supplies
each factory's `options_json_schema`. See
[runtime capabilities](python-api.md#runtime-capabilities) for supported shapes
and checkpoint layouts.

`register_numpy(runtime)` installs `numpy:expression@1`,
`numpy:table_matmul@1`, and `numpy:symbolic_matrix@1`;
`register_jax(runtime)` installs the same three identities under `jax`.
`table_matmul@1` accepts an Arrow table named `table` and same-backend array
weights named `weights`, then produces an array output. After input `Batch`
construction it makes no redundant execution copies: NumPy uses one dense
table allocation and one result; JAX permits one host staging buffer, one
device table buffer, and one device result. JAX performs no result-to-host round trip during operator execution. These are execution ceilings, not
end-to-end zero-copy claims. `symbolic_matrix@1` is the fused
table-to-array-to-table provider described in the
[symbolic matrix compilation guide](array-engine/expressions.md#symbolic-matrix-compilation).

### Projects and stores

`ProjectDocument` is the strict data-only root document for format v3.
`project_json_schema()` returns the Rust-generated schema as JSON text.
`validate_project_json(project_json)` accepts a JSON string and returns
canonical validated JSON. See [project validation](python-api.md#projects-and-persistence)
for dictionary input and validation errors.

A SQL operator may declare optional `aggregate_output` with values `"snapshot"`
or `"changelog"`. Omission and explicit `"snapshot"` are equivalent, and
canonical serialization omits the default. `"changelog"` selects the compact
single-alias stream aggregate protocol. Neither `snapshot_sql` nor
`aligned_snapshot_sql` accepts `aggregate_output`. The mode participates in
node configuration and semantic identity. See
[SQL aggregate output](table-engine/projects.md#sql-aggregate-output).

Rolling and cross-section `LatePolicySpec` supports `side_output` in native
stream projects, with `metrics_version: 1` and `schema_version: 1`. Its `late`
diagnostic port has no watermark/idle progress, but participates in aligned
checkpoints and recovery alongside normal output. Batch mode rejects this
policy. The `error` object requires `scope: "envelope"`. See the
[late-row policy contract](table-engine/rust-api.md#late-row-policy-contract) for native
ports, routing, and recovery. Python selects this policy locally through
[`with_late_output`](table-engine/python-api.md#lateoutputs-and-local-late-policy);
the global compilation argument continues to accept only error/drop.

Project v3 carries an explicit batch or stream runtime. In Python,
`Runtime.compile_batch_project(project_json)` returns a `BatchExecutionPlan`
for a graph alone or a `BatchConnectorPlan` for a
[finite connector project](table-engine/projects.md#batch-projects-and-connector-bindings).
Collection with `collect()` or `collect_async()` requires a connector plan
without a sink. Both `write_async(operation_id)` and `verify_async(operation_id)`
require a plan with a compatible sink.

Stream documents bind
graph endpoints to exact connector and format identities, refer to named
secrets, configure watermarks and managed state, and request delivery per
output as best-effort, at-least-once, or exactly-once. Trusted connector
factories and the secret resolver are runtime
registrations and are never serialized into the project.

`FileProjectStore` provides async `create`, `put`, `get`, `list`, and
`delete` plus explicit `*_blocking` forms. Import/export helpers accept safe
JSON or YAML. Continuous checkpoints are owned by
`ManagedCheckpointRuntime`; applications do not read or write checkpoint
documents through a public store.

### Continuous runner

Use this explicit interface for durable recovery, sink delivery protocols, and
application-owned lifecycle controls. For [native table connectors](python-api.md#native-stream-connectors),
`await program.start_stream_async(sources, sinks, checkpoint_directory=root)`
starts a managed job by logical name. Ordinary iteration uses the
[streaming result owner](#sql-pipelines-and-streaming-results).

`StreamingRunner(plan, sources=None, sinks=None, checkpoints=None, *,
options=None, config=None, static_inputs=None, window_key_sharding=False)`
owns async sources and sinks. Graph-only plans require explicit source/sink
bindings. With checkpointing enabled, they also require
`RunOptions(checkpoint_directory=path)`
or an explicit checkpoint runtime.
Plans returned by `compile_stream_project` own their connector bindings and
runtime and state settings. Pass the plan and any required `static_inputs`.
External binding, runtime, and storage overrides are rejected.
Before starting a managed runner, use `preflight_checkpoint_async(root)`
to verify a stable offline checkpoint or `validate_operator_state_async(root)`
to include [operator decoding](table-engine/streaming-guide.md#rehearse-a-checkpoint-upgrade).
Inspect every operator result for failures and gaps in coverage.
`start_async()` consumes the runner and returns a `StreamingJob`.
Use `trigger_checkpoint_async()`,
`shutdown_async()`, `cancel_async()`, or `wait_async()` to drive the job.
Guarded blocking forms are available outside an event loop. Connector methods
must be declared with `async def`. `static_inputs` supplies the immutable
`Batch` side values a plan declares; see
[static inputs](table-engine/streaming-guide.md#static-inputs).

Blocking `start()` owns a dedicated event-loop thread for the lifetime of its
job. Blocking terminal calls execute on that loop, and async terminal calls
from another loop are marshalled to it. Terminal `shutdown`, `cancel`, and
`wait`, whether async or blocking, release connector roots and stop and join
the owned thread; dropping the job schedules cancellation and settlement
before reclaiming it. Observer cancellation during terminal cleanup cannot
strand the thread. Once the native terminal outcome has linearized, it wins
over cancellation that arrives while the thread is being reclaimed.

### Symbolic declarations

The root `calc_flow` exports provide immutable expressions, reusable programs,
analysis, and supported SQL, row-local, rolling, cross-section, relational-DAG,
and matrix compilation. The implementation and re-exported declarations live
under `calc_flow.symbolic`. Convenience execution delegates to the internal
Rust runtime. Every expression, feature, and analysis result is immutable.
Programs are immutable, including the required lifecycle chosen at construction.
Constructors copy caller-owned sequences and mappings.

| Member                                                                                  | Contract                                                                                                           |
|-----------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| `Expr` / `ColumnExpr` / `ArrayExpr` / `TableExpr` / `Parameter`                         | Immutable typed declaration values with v1 digests                                                                 |
| `table_input(name, *, schema, entity_by=(), event_time=None, sequence_by=())`           | Declare one named table input                                                                                      |
| `parameter(name, *, kind=...)`                                                          | Declare one named static table or array input                                                                      |
| `Field(name, data_type, nullable=True)`                                                 | One exact table field declaration                                                                                  |
| `rows(size)` / `duration(micros)`                                                       | Row-count and exact-microsecond rolling frames                                                                     |
| `exact_time(...)` / `event_time_bucket(...)`                                            | Cross-section group declarations                                                                                   |
| `row` / `ts` / `cs` / `table` / `linalg` / `window`                                     | Namespace functions; `ts` includes EWMA/EMA and MACD, while `table` includes ordered relational stream-join DAGs   |
| `FeatureSet(features=())` / `.with_feature(name, value)`                                | Ordered uniquely named column expressions                                                                          |
| `TableExpr.with_columns(features=None, /, **named)`                                     | Append a mapping, named expressions, or a feature set                                                              |
| `Program(name, /, *, mode, inputs=None, outputs=())`                                    | Immutable lifecycle, declared inputs and outputs, and the declaration v1 fingerprint                               |
| `Program.for_mode(mode, /)`                                                             | Independent declaration wrapper for `"batch"` or `"stream"`, preserving update semantics                           |
| `Program.execute(inputs, /, *, ...)`                                                    | Finite named Arrow tables or owned streaming events, according to the selected mode                                |
| `with_late_output(value, /, *, allowed_lateness_micros=0)`                              | Frozen `LateOutputs(output, late)`; both TableExpr references share one stream state owner and must be consumed    |
| `Program.analyze(runtime=None, /, *, mode=None, options=None)` / `.explain(...)`        | Static analysis plus deterministic optimization and cost facts; mode defaults to the Program's mode                |
| `Program.compile_batch(runtime=None, /, *, ...)` / `.compile_stream(...)`               | Optimize and cache supported row-local, stateful, matrix, and relational-DAG strict project-v3 plans               |
| `AnalysisIssue` / `AnalysisResult`                                                      | Immutable findings with stable output/input-rooted paths                                                           |

Structural identity uses `identical()`; public comparison operators build
symbolic expressions, and converting one to `bool` fails. See the
[Python API guide](python-api.md) for the declaration, fingerprint,
analysis, and compilation contract.

## Rust modules and exports

The `calc_flow` crate re-exports its supported public types from
[`lib.rs`](../crates/calc-flow/src/lib.rs).

| Area                  | Primary APIs                                                                                                                                                                                        |
|-----------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Data                  | `Batch`, `BatchKind`, `BatchMetadata`, `TableBatch`                                                                                                                                                 |
| Batch graph           | `PipelineBuilder`, `Edge`, `PortEndpoint`, `BatchExecutionPlan`                                                                                                                                     |
| Stream plan           | `StreamExecutionPlan`, `StreamRequirements`, `DeliveryGuarantee`, `StreamRuntimeConfig`                                                                                                             |
| Operator traits       | `Port`, `OperatorMetadata`, `NodeOperator`, `BatchOperator`, `StreamOperator`, `StreamOperatorLifecycle`, `OperatorStateSnapshot`                                                                   |
| Built-in operators    | `ExpressionOperator`, `SqlOperator`, `SnapshotSqlOperator`, `RollingOperator`, `CrossSectionOperator`, `UnionOperator`, `WindowAggregateOperator`, `StreamJoinOperator`, `StreamAsofJoinOperator`   |
| Window model          | `WindowSpec`, `WindowGeometry`, `AggregateSpec`, `AggregateFunction`, `MAX_WINDOW_OVERLAP`                                                                                                          |
| Rolling model         | `RollingSpec`, `RollingOutputSpec`, `LatePolicySpec`, `LateErrorScope`, `RollingValuePolicy`                                                                                                        |
| Cross-section model   | `CrossSectionSpec`, `CrossSectionGroupingSpec`, `CrossSectionOutputSpec`, `CrossSectionValuePolicy`, `RankTieMethod`, `SortDirection`, `NullPlacement`                                              |
| Stream join model     | `StreamJoinSpec`, `StreamJoinType`, `JoinTimeBounds`, `JoinStateLimits`, `StreamJoinStatus`                                                                                                         |
| ASOF join model       | `StreamAsofJoinSpec`, `AsofJoinSide`, `AsofStateLimits`, `AsofLatePolicy`, `StreamAsofJoinStatus`, `StreamAsofJoinSideStatus`                                                                       |
| Execution             | `ExecutionOptions`, `RunResult`, `RunMetadata`, `NodeTiming`                                                                                                                                        |
| Stream model          | `StreamMessage`, `StreamMessageKind`, `StreamJobContext`, `EventTime`, `Epoch`                                                                                                                      |
| Stream channel        | `EdgeBudget`, `EnvelopeCost`, `ChannelMetrics`, `EdgeSender`, `EdgeReceiver`, `edge_channel`                                                                                                        |
| State backend         | `StateBackend`, `StateLineageBackend`, `StateLineageKey`, `StateHandle`, `LocalStateBackend`                                                                                                        |
| State manifest        | `CheckpointManifest`, `CheckpointManifestFields`, `ManifestExpectation`, `OperatorManifestEntry`, `RecoveryStatus`                                                                                  |
| UDF/providers         | `UdfRegistry`, `UdfReference`, `ProviderRegistry`, `BatchOperatorFactory`, `StreamOperatorFactory`                                                                                                  |
| Sources and sinks     | `StreamSource`, `StreamSink`, `TransactionalStreamSink`, `SourceBinding`, `SinkBinding`                                                                                                             |
| Continuous runtime    | `StreamingRunner`, `StreamingJob`, `ManagedCheckpointRuntime`, `Cursor`, `SourceEvent`, `JobStatus`, `JobOutcome`                                                                                   |
| Stream session        | `StreamSession`, `SessionWatermark`, `SessionOutput`                                                                                                                                                |
| Static inputs         | `StaticInputSpec`, `StaticInputDigest`, `StaticMutability`, `STATIC_INPUT_DIGEST_VERSION`, `StaticArraySnapshot`, `StaticArrayValues`                                                               |
| Projects              | `ProjectSpec`, `compile_project`, `validate_project`, `BatchConnectorPlan`, `compile_batch_connector_project`, `validate_batch_connector_project`                                                   |
| Persistence           | `FileProjectStore`, `LocalStateBackend`, `CheckpointManifest`                                                                                                                                       |
| Errors                | `CalcFlowError`, `Result<T>`                                                                                                                                                                        |

`SqlAggregateOutputMode` is the crate-root SQL aggregate output selector; see
[SQL operators](table-engine/rust-api.md#sql-operators).

`compile_project` produces a `BatchExecutionPlan`. `compile_batch` and
`compile_stream` are the Rust graph-compilation entry points. A
`StreamExecutionPlan` is consumed by the public source-driven
`StreamingRunner`. The runner owns source and sink bindings plus a
`ManagedCheckpointRuntime`; `start(self)` consumes it and returns the sole
`StreamingJob` lifecycle owner. `StreamSession::new` instead consumes an
admitted plan for synchronous, in-memory pushes on the calling thread. Rust
callers can also use `StreamSession::new_with_checkpoints` to start a fresh
managed durable lineage, `StreamSession::restore` to resume the highest complete
session epoch after validating lineage compatibility, and
`StreamSession::checkpoint` to capture state synchronously; see
[caller-driven stream sessions](table-engine/rust-api.md#caller-driven-stream-sessions). Static array inspection uses `StaticArraySnapshot` and `StaticArrayValues`.
`Batch::static_array_snapshot()` is an explicit owned host-neutral copy for a
latched static array: its backend, dtype, shape, optional full null bitmap, and
compact scalar carrier are available through read-only accessors. The snapshot
and value enum are non-exhaustive and intentionally provide no `Clone`,
payload-bearing `Debug`, serde, or mutation surface.

Python static placement creates one transient `O(n)` snapshot clone per placed
static input inside a blocking worker. `static_placement_bytes` is the logical
provider-transfer count — dtype width multiplied by logical element count —
reported on first placement and zero for cached later micro-batches. It does
not measure peak memory, process RSS, or the internal snapshot clone; the
engine latch, snapshot carriers, Python host list, NumPy storage, and a
provider-owned JAX result may coexist during first placement.

`EdgeBudget::new(R, B)` caps queued
envelopes and charged rows independently at `R`, plus charged bytes at `B`.
Direct `edge_channel` callers must choose
`R >= max(required_row_limit, required_simultaneous_messages)`.

Generate local rustdoc with:

```bash
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
```

## Error categories

Rust returns `CalcFlowError` variants. Python exposes the stable hierarchy:
`CalcFlowError`, `ConfigError`, `CompileError`, `ExecutionError`,
`ProviderError`, `CheckpointError`, `CancelledError`,
`StreamingRuntimeError`, and `CheckpointPublicationUnknownError`.
`ProjectValidationError` is a separate `ValueError` for `ProjectDocument`
validation, with structured `errors()` entries.

Invalid user documents and graph definitions are configuration/compile errors;
execution, callbacks, source/sink failures, cancellation, and checkpoint
storage preserve their more specific categories.

`CalcFlowError::TaskPanicked { task_id, message }` reports a captured private
runtime task panic. Internally captured panic text is valid UTF-8 and at most
1,024 bytes including the ellipsis. Python maps an unexpected native panic
through its existing `ExecutionError` category. Public continuous lifecycle
failures use payload-safe `StreamingRuntimeError` projections; indeterminate
manifest publication uses `CheckpointPublicationUnknownError`.

`StreamSession` errors are ordinary `CalcFlowError` values rather than
`StreamingError` projections, and contained operator panics surface as
`CalcFlowError::Operator` with a `panicked: ` message. Python maps them to
the hierarchy above and raises `RuntimeError` for calls on a failed,
finished, closed, or busy session.

## Version and compatibility

The Rust crate and Python binding are versioned `2026.12.5` in this checkout.
Project format version `3` governs serialized projects. Managed runner and
durable session checkpoints use manifest version `4` with `job_kind="runner"`
or `job_kind="session"`.
The Rust `CheckpointManifest` format `3` applies to direct state transactions.
These protocol versions are independent of the package version. Studio lives in the
[calc-flow-studio](https://github.com/wegamekinglc/calc-flow-studio)
repository and is versioned there.

Package versions use calendar versioning (`YYYY.M.D` release dates).

Projects accept strict format `3`. See
[projects and persistence](projects-guide.md) for validation and storage.
