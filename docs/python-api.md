# Shared Python API

[Documentation](README.md) / Python API

This reference covers options and lifecycle contracts shared by the
[table engine](table-engine/python-api.md) and
[array engine](array-engine/python-api.md). Use the
[expression reference](symbolic-api.md) for declaration and analysis.

The `calc-flow-python` and explicitly installed `calc-flow-python-v3`
distributions expose the same Python expressions and Arrow execution over the
internal Rust runtime through PyO3. CPython 3.9 or newer is required. This
reference describes version `2026.12.30` in the current checkout. To follow it,
use a source build when the published package has a different version.

The [portable release](https://pypi.org/project/calc-flow-python/2026.12.30/)
includes [cross-section sessions and replay by timestamp](table-engine/streaming-guide.md#cross-section-execution-choices)
and the file connector for `cf.io` and `BatchConnectorPlan`. For
service connectors, [build a wheel with the required features](table-engine/connectors/README.md#prepare-the-python-environment).

On this page:

- [Install and develop](#install-and-develop)
- [Compute Arrow data](table-engine/python-api.md#compute-arrow-data)
- [Run options](#run-options)
- [Table expressions and names](table-engine/python-api.md#table-expressions-and-names)
- [Reusable programs and collection](table-engine/python-api.md#reusable-programs-and-collection)
- [SQL and pipeline composition](table-engine/python-api.md#sql-and-pipeline-composition)
- [Streaming results](table-engine/python-api.md#streaming-results)
- [Stream sessions](table-engine/python-api.md#stream-sessions)
- [LateOutputs and local late policy](table-engine/python-api.md#lateoutputs-and-local-late-policy)
- [Bounded backward ASOF Join](table-engine/python-api.md#bounded-backward-asof-join)
- [Choosing an integration API](table-engine/python-api.md#choosing-an-integration-api)
- [Table batches and builder](table-engine/python-api.md#table-batches-and-builder)
- [Multi-input SQL](table-engine/python-api.md#multi-input-sql)
- [Trusted Python scalar UDFs](table-engine/python-api.md#trusted-python-scalar-udfs)
- [Runtime capabilities](#runtime-capabilities)
- [Execution options and provider context](#execution-options-and-provider-context)
- [Async execution](#async-execution)
- [Native arrays](array-engine/python-api.md#native-arrays)
  - [Prepared native array graphs](array-engine/python-api.md#prepared-native-array-graphs)
  - [Native array sessions](array-engine/python-api.md#native-array-sessions)
- [NumPy and JAX](array-engine/python-api.md#numpy-and-jax)
- [Symbolic declarations and static analysis](#symbolic-declarations-and-static-analysis)
- [Projects and persistence](#projects-and-persistence)
- [Streaming runner](table-engine/python-api.md#streaming-runner)
- [Exceptions](#exceptions)
- [More examples](#more-examples)

## Install and develop

```bash
uv add calc-flow-python
uv add "calc-flow-python[numpy]"  # optional
uv add "calc-flow-python[jax]"    # optional
```

Both distributions install `pyarrow` and `typing-extensions`. On CPython
3.9–3.11 they also install `pyarrow-hotfix`. The
`array` extra installs both NumPy and JAX; `benchmark` and `dev` are not runtime
requirements. Project-document validation uses the native Rust runtime and does
not require Pydantic. Maturin is required for source builds, not for installing
a prebuilt wheel.

On processors with x86-64-v3 support, use `uv add calc-flow-python-v3` in a
clean environment when a v3 release is available for the version you need.
Both distributions provide the `calc_flow` import package, so install exactly
one. See
[getting started](getting-started.md#install-published-packages) for supported
platforms, optional-provider extras, and the coexistence error.

From a source checkout:

```bash
uv sync --extra dev
uv run maturin develop
```

## Run options

Pass one immutable `cf.RunOptions` to batch collection, stream results, a
caller-driven session, or an explicit runner. Reuse the value across runs.
Watermark mappings are copied when options are created, and a checkpoint path
is captured as a string. Each runner or session opens its own managed handle
for that directory.

```python
options = cf.RunOptions(
    execution=cf.ExecutionOptions(settings={"request": "orders"}),
    datafusion=cf.DataFusionConfig(target_partitions=4),
)
result = orders_output.collect(orders, options=options)
```

| Field                  | Entry points                                                                                  |
|------------------------|-----------------------------------------------------------------------------------------------|
| `execution`            | `compute`, table `collect`, compiled batch execution, and their async forms                   |
| `datafusion`           | `compute`, table `collect`, their async forms, `stream`, `session`, and Program compilation   |
| `stream`               | `stream`, `session`, and graph-only `StreamingRunner`                                         |
| `watermarks`           | `stream` and `session`                                                                        |
| `checkpoint_directory` | `session` and graph-only `StreamingRunner`                                                    |
| `restore`              | `session`, where `True` resumes the highest complete session epoch                            |
| `portability`          | `Program.collect/collect_async`, `Program.stream`, and `Program.compile_batch/compile_stream` |

The `session` entries above describe table sessions. `ArrayExpr.session`
accepts only `stream`, `checkpoint_directory`, and `restore` from
`RunOptions`. Supplying `datafusion` or `watermarks` raises `ValueError`.

For local file publication, `Program.write_async` accepts `execution`,
`datafusion`, and `portability`. Pass the same options to a batch
`Program.to_project` export. It checks the portability request and saves
the DataFusion settings. Execution limits apply only to the write.
Stream exports reject the `options` keyword when it has a non-None value.

`Program.execute` accepts the options for the lifecycle it dispatches.
`ArrayExpr.collect_array` accepts `ExecutionOptions` and
`ArrayExecutionOptions` through its own arguments.
Existing `ExecutionOptions` arguments and named controls remain valid.
Supplying the same setting through two arguments raises `TypeError`.
An option that does not apply to an entry point raises `ValueError`.
Omitting `restore` leaves the choice unset. An explicit `restore=False`
selects a fresh session and counts as a supplied option.
`dataclasses.replace` preserves this distinction.
A compiled batch plan accepts execution settings. To change DataFusion
settings, compile the declaration again with those settings. Projects read
DataFusion settings from `graph.datafusion`, and builders accept the same value
through `PipelineBuilder.with_datafusion_config(options=...)`.

DataFusion defaults to fixed parallelism with one target partition.
The opt-in `auto`, `auto_rows`, and `auto_plan` modes cap partitions by host
capacity and `max_partitions` (32 by default). Input size, available entity
statistics, and serial operators can reduce that budget. The default row
threshold is 10,001, with at least 65,536 rows per useful partition.
Streaming backpressure uses `StreamRuntimeConfig.edge_budget`. Native
stream workers use the runtime's existing scheduler.

Convenience streams default to checkpointing off. Set
`stream=cf.StreamRuntimeConfig(checkpointing=True)` for temporary checkpoints.
An explicit runner defaults to checkpointing on and requires managed storage.
Project-backed runners take their runtime and storage settings from the project.
A session defaults to in-memory state and enables durable v4 capture when
given a directory. Set `restore=True` with that directory to resume. Use the
same effective plan configuration when reopening checkpoints. Changes to
DataFusion settings used by the plan may require a new lineage.

Synchronous batch methods, session construction and checkpoint capture, and
blocking runner methods require a thread without a running Python event loop.
Use the async batch and runner methods from asyncio. Owned streams use
`async with` and `async for`. An existing session can synchronously `push`,
`advance`, `finish`, or `close` on a Python event-loop thread.

## Runtime capabilities

`Runtime.capabilities()` returns a frozen `RuntimeCapabilities` value. It is a
data-only snapshot: callbacks and source/import paths are neither returned nor
inspected.

```python
from calc_flow import (
    ProviderOption,
    ProviderOptionsSchema,
    Runtime,
)


def normalize_callback(batch, options):
    return batch


runtime = Runtime()
runtime.register_provider(
    "acme",
    "normalize",
    "1",
    normalize_callback,
    options_schema=ProviderOptionsSchema(
        fields=(ProviderOption("scale", "number", required=True),)
    ),
)
snapshot = runtime.capabilities()

assert snapshot.schema_version == 5
assert snapshot.scope.kind == "runtime_session"
assert snapshot.scope.revision == 1
assert snapshot.providers[0].name == "normalize"
```

The public frozen values are `ProviderOption`, `ProviderOptionsSchema`,
`ProviderPort`, `ProviderCapability`, `UdfCapability`, `OperatorCapability`,
`ConnectorCapabilities`, `ConnectorCapability`, `CapabilityRule`,
`ProviderArrayRules`, `RuntimeSessionScope`, and
`RuntimeCapabilities`. Provider option schema
version 1 supports only named scalar string, integer, number, or boolean
fields. `options_schema=None` means no declarative editor is available; it
does not mean every option is valid. The provider callback remains
authoritative during compilation.

Capability schema version 5 includes option-defined provider ports and
`ProviderCapability.state_layouts` in the closed provider record. Project
documents use format 3, and managed checkpoint manifests use version 4.
`OperatorCapability` and
`ProviderCapability` report
`modes`, `finality`, `stateful`, `microbatch_invariant`, `requires_watermark`,
`checkpoint_support`, `state_version`, `deterministic`, and `replay_safe`;
both report `state_layouts`, the advertised checkpoint layout inventory.
Inspect the native operator contract when evaluating checkpoint compatibility.
Providers additionally report
`supports_static_inputs`, `partition_contract`,
and optional `array_rules`. The vocabularies are closed: execution modes are
`batch` and `stream`; output finality is `per_row_final`,
`group_final_append_only`, or `unproven`; checkpoint support is `stateless`,
`checkpointed_stateful`, or `unproven`; and a provider partition contract is
`none`, `row_axis_independent` or `single_ordered_sequence`. The last means one
state owner consumes vector positions in single-ingress arrival order, without
independent partitions or implicit input alignment. `state_version` is a
positive integer
exactly when `checkpoint_support` is `checkpointed_stateful` and `None`
otherwise, a `stateless` capability must set `stateful=False`, and
`state_layouts` is a strictly ascending tuple of positive integers. It must
be nonempty for `checkpointed_stateful` and empty otherwise. The semantic
`state_version` and physical layout numbers are independent; the inventory
does not have to contain `state_version`.
Construction validates strictly and fails closed: closed-vocabulary and
cross-field violations raise `ValueError`, while non-strict data (a `list`
where a tuple is declared, a non-`bool` boolean field) raises `TypeError`.

`ProviderCapability.port_binding` defaults to `"fixed"`, preserving existing
port tuples and `options_schema`; `options_json_schema` defaults to `None`.
With `port_binding="options"`, both fixed port tuples are empty because the
required names, kinds and flags come from `options.inputs` and
`options.outputs`. This mode requires immutable strict JSON Schema text in
`options_json_schema`, and `options_schema` must be `None`. The two schema
fields cannot be combined. Empty tuples in this mode do not mean zero ports.
Fixed-port capabilities may also carry strict `options_json_schema` text when
`options_schema is None`; their explicit port tuples remain authoritative.
Old fixed-port records without JSON Schema retain their defaults.

`CapabilityRule` identities are closed and versioned. The accepted identities
are `array_api_safe_dtype@1`, `elementwise_broadcast@1`,
`feature_axis_reduction@1`, `table_matmul_static_rhs@1`,
`native_float_bool_dtype@1`, `native_scalar_vector_broadcast@1`,
`native_packed_rank2@1`, `native_matmul@1`, `native_axis_reduction@1`,
`native_table_static_rhs@1`, `native_float_dtype@1`,
`native_sequence_vector@1`, `native_sequence_indicators@2` and
`native_sequence_indicators@3`; any other
name/version pair fails construction.
The three matrix rules describe IR2 packed shapes, multiplication and axis
reductions; IR1 retains its scalar/vector shape rules. The sequence vector rule
retains IR1 vector shapes. The indicator rule names IR2's per-kernel alternatives:
RSI uses a vector and ATR uses packed high/low/close rows. The version-3 rule
adds MACD vector input with packed `[n, 3]` line/signal/histogram output. Dispatch by IR version
and kernel; listed alternatives do not allow every kernel to use every shape.
These rules establish neither table lineage nor a general array stream API.
`ProviderArrayRules` pairs the exact
`supported_dtypes` tuple with a `safe_dtype_rule` and `shape_rules`, and
stores both tuples sorted by identity.

The `operators` tuple contains the following built-in capability records.
The two [snapshot SQL modes](table-engine/sql-engine.md#choose-the-input-history-and-output-updates)
share the same state version and layout number. Their checkpoint lineages
are distinct.

| Operator                 | Modes         | Finality                | Checkpoint support    | State version | State layouts       |
|--------------------------|---------------|-------------------------|-----------------------|---------------|---------------------|
| `aligned_snapshot_sql@1` | stream        | unproven                | checkpointed_stateful | 1             | 1                   |
| `bounded_order@1`        | batch, stream | group_final_append_only | checkpointed_stateful | 1             | 1, 2                |
| `bounded_over@1`         | batch, stream | group_final_append_only | checkpointed_stateful | 1             | 1, 2                |
| `cross_section@1`        | batch, stream | group_final_append_only | checkpointed_stateful | 1             | 1                   |
| `distinct@1`             | batch, stream | group_final_append_only | checkpointed_stateful | 1             | 2, 3                |
| `expression@1`           | batch, stream | per_row_final           | stateless             | —             | —                   |
| `rolling@1`              | batch, stream | per_row_final           | checkpointed_stateful | 1             | 1, 2, 3, 4, 5, 6, 7 |
| `snapshot_sql@1`         | stream        | unproven                | checkpointed_stateful | 1             | 1                   |
| `sql@1`                  | batch, stream | unproven                | checkpointed_stateful | 2             | 3, 4, 5, 6          |
| `stream_asof_join@1`     | batch, stream | group_final_append_only | checkpointed_stateful | 3             | 12                  |
| `stream_join@1`          | batch, stream | unproven                | checkpointed_stateful | 1             | 12                  |
| `window@1`               | batch, stream | group_final_append_only | checkpointed_stateful | 1             | 1, 2                |

The rolling inventory includes retained-history, accumulator, indicator and
shared typed-state layouts through layout `7`. The SQL inventory includes
compact, retained-input, and restricted replacement aggregate layouts. The
`stream_join@1` entry advertises inner layout `12`. Left semi and left anti
use layouts `13` and `14`, respectively. See
[join output materialization and recovery](table-engine/streaming-guide.md#join-output-materialization-and-recovery) and
[native rolling state](table-engine/compiler.md#native-rolling-state) for the
implemented encoding and restore rules.

`cross_section@1`, `rolling@1`, `stream_asof_join@1`, `stream_join@1`, and
`window@1` describe stream state and watermark requirements. Finite joins and
windows finalize complete inputs in fresh temporary state without watermarks
or checkpoint recovery. Aggregate-bearing
`sql@1` is stateful without requiring one. Row-local SQL remains stateless.
`bounded_over@1`, `cross_section@1`, `distinct@1`, `expression@1`, `rolling@1`,
`stream_asof_join@1`, and `window@1` are micro-batch invariant. The capability
registry reports `deterministic=False` and `replay_safe=False` for the general
`bounded_order@1` operator. Individual declarations can establish a stable
tie order with `sequence_by`. The other entries report `deterministic=True`
and `replay_safe=True`. For `sql@1`, exactly-once stream plans reject nodes
that select volatile registered UDFs. Stream compilation rejects SQL queries
that call volatile built-ins such as `random()` or clock functions such as
`now()`, `current_date()`, and `current_time()`.

Neither `register_provider` nor `register_mapping_provider` accepts lifecycle
metadata, so a registered provider's entry is always batch-only with
conservative values: `modes=("batch",)`, `finality="unproven"`,
`stateful=False`, `microbatch_invariant=False`, `requires_watermark=False`,
`checkpoint_support="stateless"`, `state_version=None`,
`deterministic=False`, `replay_safe=False`, `supports_static_inputs=False`,
`partition_contract="none"`, and `array_rules=None`. Lifecycle keys forged
onto a [trusted registration record](#trusted-registration-records) are
unlisted keys: they are ignored rather than upgrading the entry, and omission
never opts a provider into stream execution. `finality="unproven"` means
registration evidence establishes no output-finality contract; it is the
truthful conservative value for a batch-only registration and does not narrow
existing batch selectability.

The trusted `register_numpy` and `register_jax` helpers additionally attach
process-local stateless stream proofs to their `expression@1` and
`symbolic_matrix@1` registrations. Those provider entries report
`modes=("batch", "stream")`,
`finality="per_row_final"`, `microbatch_invariant=True`,
`deterministic=True`, `replay_safe=True`, and a `row_axis_independent` array
contract. `expression@1` carries `elementwise_broadcast@1` and does not support
static inputs; `symbolic_matrix@1` carries the matrix shape rules and does.
The public `Runtime.register_provider` and
`Runtime.register_mapping_provider` signatures have no lifecycle arguments,
so an arbitrary Python callback remains batch-only rather than acquiring this
proof from caller-supplied metadata.

`calc_flow.array.register_native(runtime)` atomically registers the Rust
`native:array_expr@1` batch factory, `native:table_array@1` batch/stream
bridge and `native:array_sequence@1` stateful stream factory. These are four
lifecycle entries under three identities. Their frozen capabilities and complete
options JSON Schemas come from Rust. The array/table factories use option-defined
ports. The sequence factory has explicit fixed ports. The array factory
supports native Boolean/float32/float64 scalars, vectors and packed matrices.
Scalars broadcast and pairs of vectors require equal lengths. Matrix operands
enable [trailing-axis broadcasting](array-engine/python-api.md#native-arrays). Numeric promotion
preserves float32 unless an operand is float64. IR version 1 admits scalars and
vectors. IR version 2 also supports matrices, matmul, reshape, transpose and
axis reductions.

The array factory reports `modes=("batch",)`, `stateful=False`,
`microbatch_invariant=False`, `requires_watermark=False`,
`checkpoint_support="unproven"`, `state_version=None`,
`supports_static_inputs=True`, `partition_contract="none"` and
`finality="unproven"`. Static inputs here cover finite batch parameters.
Its `state_layouts=()`; rolling state starts fresh on every batch invocation.
The table bridge reports
`modes=("batch", "stream")`, `stateful=False`, `microbatch_invariant=True`,
`checkpoint_support="stateless"`, `supports_static_inputs=True`,
`partition_contract="row_axis_independent"`, `state_layouts=()` and
`finality="per_row_final"`. It admits one table input with row-preserving native
work and an optional latched static matrix RHS. All three native factories
report `deterministic=True` and
`replay_safe=True` for identical inputs on the same implementation and numeric
contract; these claims do not promise cross-platform bitwise equality or delivery
guarantees. The sequence factory instead reports `modes=("stream",)`,
`stateful=True`, `microbatch_invariant=True`, `requires_watermark=False`,
`checkpoint_support="checkpointed_stateful"`, `state_version=1`,
`state_layouts=(1, 2, 3, 4)`, `supports_static_inputs=False`,
`partition_contract="single_ordered_sequence"` and `finality="per_row_final"`.
It uses explicit required array `input`/`output` ports and its own closed options
schema. Its checkpoint and managed restart contract belongs to that native
factory, not to a Python stateless-provider marker.
Its earlier IR1-only profile remains valid frozen evidence with layouts `(1,)`
and `native_sequence_vector@1`. The IR1/IR2 profile requires both supported
layouts, the vector rule and `native_sequence_indicators@2`, and the complete
closed schema alternatives. The IR3 profile includes layout 3,
`native_sequence_indicators@3` and a schema branch for MACD. The IR4 profile
includes layout 4 and a schema branch that also accepts `rolling_std`.
Incomplete or crossed profile evidence fails validation. Registration always
records its actual Rust producer's descriptor.

Use the array/table factories through native ArrayExpr declarations, advanced
`PipelineBuilder.external` or project surfaces. The sequence factory uses
advanced stream bindings. Registration retains no Python callback or provider
root. It prepares all three frozen capabilities before atomic
native insertion, publishes three registration records and invalidates symbolic
caches once. A collision in any native lifecycle, invalid descriptor, or cleared
runtime leaves records, capability revision and caches unchanged. Querying the
Rust descriptors alone does not register a provider.

Compiled-in connector registrations surface on the snapshot's `connectors`
tuple as `ConnectorCapability` entries. Each entry pairs its
`(provider, name, version)` identity and `source`/`sink`/`both` kind with a
`ConnectorCapabilities` value (`delivery`, `replay`, `watermark`,
`transaction`, and the `snapshot`/`polling`/`cdc`/`lookup` flags), the
declared formats, an options schema, and the `finite_read` and `finite_write`
flags. The inventory includes identities registered in either the finite or
streaming lifecycle. When an identity supports both, the streaming
descriptor supplies the capability metadata.

For a specific operation, use the `finite_read`, `finite_write`,
`stream_read`, or `stream_write` prefix with `_formats` and
`_options_schema`. For example, file `finite_read_formats` includes Arrow
IPC and `finite_write_formats` contains only Parquet. An unavailable
direction has empty metadata. Some connectors use no named format.
Factories with a shared schema can supply it in both directions.
The original `formats` and `options_schema` remain the registration overview.
For Kafka, select the source-only `avro` format through `options.format`.
The top-level binding format cannot select Avro.

`ConnectorCapability` takes a snapshot of all five option schemas at
construction. Each schema must be a mapping. The snapshot stores lists and
tuples as tuples and makes every nested mapping read-only. Changing the
original containers leaves the snapshot intact. Assigning a key in a
snapshot raises `TypeError`, even in a nested mapping.

The session ID is stable for one runtime. Revision equals the number of
successful registration records. The native bundle advances it by three across
four lifecycle entries; a rejected bundle leaves it unchanged. NumPy/JAX helpers add
`expression@1`, mapped `table_matmul@1`, and mapped `symbolic_matrix@1` as
separate entries, so one helper normally advances by three and can expose a
real partial success if a later entry already exists. Previously returned
snapshots remain isolated from later revisions. Snapshots are immutable and
defensively copied: mutating a caller-owned sequence after registration cannot
change a returned snapshot. Operators sort by `(kind, version)`; providers and
UDFs sort by `(provider, name, version)`.

### Trusted registration records

`capabilities()` is the data-only view of a runtime. Two further `Runtime`
methods return the registrations themselves, for an embedder that lists them
or rebuilds them on another runtime:

```python
def registration_snapshot(self) -> tuple[dict[str, Any], ...]: ...


def capability_registration_snapshot(
    self,
) -> tuple[RuntimeCapabilities, tuple[dict[str, Any], ...]]: ...
```

`registration_snapshot()` returns this runtime's successful trusted
registrations, oldest first. `capability_registration_snapshot()` returns
`capabilities()` and `registration_snapshot()` as one consistent pair. Each
record is a fresh plain `dict`. Python registrations retain their live
callable; a `native_provider` record holds identity and a frozen Rust-derived
`ProviderCapability`, without a callable. Records are process-local trusted
values, not a project serialization format.

Records are returned in registration order. The table describes the keys Calc
Flow produces today: a record carries every listed key with the listed type
and presence rule. A record may also carry keys the table does not list (see
unlisted keys below). Key order inside a record is not guaranteed.

| Kind              | Key                             | Value type                          | Present                            |
|-------------------|---------------------------------|-------------------------------------|------------------------------------|
| `provider`        | `kind`                          | `str`, equal to `"provider"`        | always                             |
| `provider`        | `provider`, `name`, `version`   | `str`                               | always                             |
| `provider`        | `callback`                      | callable                            | always                             |
| `provider`        | `options_schema`                | `ProviderOptionsSchema` or `None`   | always                             |
| `provider`        | `accepts_context`               | `bool`, equal to `True`             | only when registered with `True`   |
| `provider`        | `provider_mode`                 | `str`, equal to `"mapping"`         | only for mapping providers         |
| `provider`        | `input_ports`, `output_ports`   | `tuple[tuple[str, str], ...]`       | only for mapping providers         |
| `native_provider` | `kind`                          | `str`, equal to `"native_provider"` | always                             |
| `native_provider` | `provider`, `name`, `version`   | `str`                               | always                             |
| `native_provider` | `capability`                    | frozen `ProviderCapability`         | always                             |
| `scalar_udf`      | `kind`                          | `str`, equal to `"scalar_udf"`      | always                             |
| `scalar_udf`      | `provider`, `name`, `version`   | `str`                               | always                             |
| `scalar_udf`      | `input_types`                   | `tuple[str, ...]`                   | always                             |
| `scalar_udf`      | `return_type`, `volatility`     | `str`                               | always                             |
| `scalar_udf`      | `function`                      | callable                            | always                             |
| `kafka_decoder`   | `kind`                          | `str`, equal to `"kafka_decoder"`   | always                             |
| `kafka_decoder`   | `name`, `version`               | non-empty `str`                     | always                             |
| `kafka_decoder`   | `function`                      | callable                            | always                             |

- A `provider` record without `provider_mode` came from `register_provider`.
  A missing `accepts_context` means `False`.
- Port pairs are `(port_name, batch_kind)` in declaration order;
  `batch_kind` is `"table"` or `"array"`.
- A `kafka_decoder` record has no `provider` key and exists only on wheels
  built with `connector-kafka`.
- A `native_provider` record comes from `calc_flow.array.register_native`;
  its three records describe one array/sequence/table factory bundle. Replay
  that bundle
  by calling the helper once on the target runtime, rather than once per record.
  Missing identities or a contradictory sequence lifecycle fail validation;
  native snapshots never silently downgrade to a two-identity bundle.
- The listed keys of a record are the arguments of the one successful call
  that produced it: `register_provider`, `register_mapping_provider`,
  `register_scalar_udf`, `register_kafka_decoder`, or
  `calc_flow.array.register_native`.

Read records as a tolerant reader. Adding a record kind or adding a key is
not a breaking change. Removing or retyping a listed key, changing a presence
rule, or changing record order is breaking and is announced in
[CHANGELOG.md](../CHANGELOG.md) with its migration. Consumers read `kind`
first and use only the listed keys. A consumer that lists registrations may
skip kinds it does not handle. A consumer that replays them must treat a
skipped kind as a registration missing from the target runtime, and fail or
report it when the workload references it.

Replaying a record through the public registration methods reproduces its
identity, callable, ports, options schema, and context opt-in. For scalar UDFs
and batch-only providers that is the whole registration. That is not the whole
registration for the `expression@1` and `symbolic_matrix@1` providers
installed by `register_numpy` and `register_jax`: their stream capability
comes from a process-local proof that no public registration method accepts,
so a replayed copy is batch-only.
To get them with stream capability on another runtime, call the same helper
there instead of replaying their records. Do not present a replayed runtime
as equivalent to its source unless the `ProviderCapability` entries of the
replayed providers compare equal on both.

Records can carry unlisted keys holding private process-local values; today
`stream_lifecycle` on the records of those helper-installed providers is the
only one. Unlisted keys carry no compatibility promise, and no public
registration method accepts one, so a lifecycle key added to a record never
upgrades a provider. Build each registration call, and anything you
transport, from the listed keys only.

A snapshot copies the containers and shares the values:

- Fresh on every call: the outer `tuple` and each record `dict`. Adding,
  replacing, or deleting keys in a returned record never affects the runtime,
  a later snapshot, or another caller's snapshot.
- Shared by reference: every value. `callback` and `function` are the
  registered objects themselves, with their closures and state.
  `options_schema` is the frozen instance passed at registration. Port and
  input-type values are immutable tuples built from the caller's sequences at
  registration. A native record's `capability` and its nested array rules are
  frozen values; its JSON Schema is immutable text.
- All shared values other than the callables are immutable, so sharing is
  observable only through a callable.
- Neither snapshot method calls, inspects, or serializes a registered
  callable.
- Records are not data-only. They are not JSON-serializable and must not
  enter a project, checkpoint, catalog, REST payload, or log. Projects still
  name a registration only by its identity, and `capabilities()` remains the
  data-only view.
- Calc Flow makes no transport promise. Moving a record to another process
  means serializing its callable under the caller's own trust decision;
  deserializing it there executes code.

`capability_registration_snapshot()` derives both values from one copy of the
runtime's records, which is what makes the pair consistent. A snapshot never
observes a single registration call half-applied; a helper such as
`register_numpy` is several such calls and is not atomic. For one returned
pair `capabilities, records`:

- `records` are the registrations that `capabilities` describes at
  `capabilities.scope.revision`.
- `capabilities.providers` has exactly one entry per `provider` or
  `native_provider` record and
  `capabilities.udfs` one per `scalar_udf` record, with the same identities.
  Capability entries are sorted by identity while records keep registration
  order, so match them by `(provider, name, version)` rather than by
  position. `kafka_decoder` records have no capability entry.
- With no registration call, including a `register_numpy` or `register_jax`
  call, running or completing in between,
  `capabilities == runtime.capabilities()` and
  `records == runtime.registration_snapshot()`.

Across calls on one `Runtime`, `scope.session_id` is constant and
`scope.revision` never decreases; a successful registration advances it as
described above. Compare revisions for equality only: do not derive a record
count or a number of registrations from one.

On one `Runtime`, equal `(scope.session_id, scope.revision)` means the same
registrations in the same order with the same callables. It does not mean
equal provider lifecycle fields: the stream-proof step of `register_numpy` and
`register_jax` updates an existing record without advancing the revision.
Through the public API the difference is observable only when another thread
takes a snapshot while one of those helpers is running.

The example registers a mapping provider, takes one pair, and replays its
records onto a second runtime through the public registration methods:

```python
from calc_flow import Runtime
from calc_flow.array import register_native
from calc_flow.capabilities import runtime_capabilities


def scale(inputs, options):
    return {"output": inputs["weights"]}


parent = Runtime()
parent.register_mapping_provider(
    "acme",
    "scale",
    "1",
    scale,
    input_ports=(("table", "table"), ("weights", "array")),
    output_ports=(("output", "array"),),
)
register_native(parent)

capabilities, records = parent.capability_registration_snapshot()
assert capabilities.providers[0].name == records[0]["name"] == "scale"
runtime_capabilities(
    session_id=capabilities.scope.session_id,
    revision=capabilities.scope.revision,
    package_version=capabilities.package_version,
    registrations=records,
)  # Validate complete native bundle evidence before replaying any records.

worker = Runtime()
native_bundle_replayed = False
for record in records:
    if record["kind"] == "native_provider":
        if not native_bundle_replayed:
            register_native(worker)
            native_bundle_replayed = True
        continue
    if record["kind"] != "provider":  # read kind before any other key
        raise ValueError(f"cannot replay a {record['kind']} registration")
    identity = (record["provider"], record["name"], record["version"])
    options = {
        "options_schema": record["options_schema"],
        "accepts_context": record.get("accepts_context", False),
    }
    if record.get("provider_mode") == "mapping":
        worker.register_mapping_provider(
            *identity,
            record["callback"],
            input_ports=record["input_ports"],
            output_ports=record["output_ports"],
            **options,
        )
    else:
        worker.register_provider(*identity, record["callback"], **options)

# A batch-only provider replays completely; a helper-installed one does not.
assert worker.capabilities().providers == capabilities.providers
```

This example replays within the same native implementation/profile. Frozen
IR1 evidence is not rewritten into IR2 evidence. A target registration queries
its own Rust descriptor; equality or portability across implementation profiles
and package upgrades is not promised by these process-local records.

## Execution options and provider context

Use the frozen native `ExecutionOptions` value to attach run-scoped settings
and an absolute UTC deadline:

```python
from datetime import datetime, timedelta, timezone

from calc_flow import ExecutionOptions

options = ExecutionOptions(
    settings={"request": {"tenant": "demo", "attempt": 1}},
    deadline=datetime.now(timezone.utc) + timedelta(seconds=30),
)
result = plan.execute({"input": batch}, options=options)
```

Every object position in `settings` may use a
`collections.abc.Mapping`. Calc Flow calls each mapping's `items()` once,
consumes that iterator once, and copies it to a built-in `dict`; it does not
consult `len()`, `keys()`, or `__getitem__()`. Mapping subclasses are accepted,
while sequence containers must be exact built-in `list` values. Object keys
and leaves must be exact built-in `str`, `None`, `bool`, `int`, or finite
`float` values. Integers must be in `-2**63 .. 2**64 - 1`. Coercion-only
objects, unsupported subclasses, tuples, sets, bytes, duplicate keys,
surrogate code points, excessive depth, and cycles are rejected. Validation
errors expose only stable settings paths and fixed messages; exceptions from
caller mappings are not retained or chained.

Construction deep-copies the complete accepted graph; mutating the source or
any nested caller container cannot change the options. Every
`options.settings` read returns another deep `dict`/`list` copy, so mutating an
observation cannot change a later read or execution. Omitting `settings`
creates an empty mapping, and passing `None` explicitly has the same meaning.
`deadline` accepts `None` or any valid timezone-aware `datetime`. Calc Flow
normalizes every accepted offset to `datetime.timezone.utc` and preserves
microseconds; it rejects naive, invalid, and out-of-range UTC conversions with
fixed redacted errors.

The `ExecutionOptions(settings, deadline)` constructor accepts positional or
keyword arguments. In contrast, `options` is keyword-only in both
`plan.execute(inputs, *, options=None)` and
`plan.execute_async(inputs, *, options=None)`. Pass an `ExecutionOptions`
directly or wrap it in `RunOptions(execution=...)`. Omitting the plan option
uses the default execution settings.

Provider callbacks remain two-argument callables unless the registration
explicitly opts into run context:

```python
def contextual_provider(batch, provider_options, context):
    tenant = (context.settings or {}).get("request", {}).get("tenant")
    return batch


runtime.register_provider(
    "acme",
    "contextual",
    "1",
    contextual_provider,
    accepts_context=True,
)
```

A single provider callback receives one `Batch`: `(batch, provider_options)`
when `accepts_context=False`, the default, or
`(batch, provider_options, context)` when it is true. A mapping provider
registered with `register_mapping_provider` receives its named input mapping
instead: `(inputs, provider_options)` when false or
`(inputs, provider_options, context)` when true.

Each callback is invoked exactly once under the selected ABI. The frozen,
engine-created `ProviderContext` exposes the authoritative run
`context.settings` and `context.deadline`, not values merged into the separate
compile-time `provider_options` mapping. Every settings read returns a fresh
deep copy, and the deadline is the normalized aware UTC value or `None`. The
flag must be an exact `bool`; Calc Flow does not infer arity or retry a
callback after `TypeError`. Native cancellation tokens are intentionally not
part of the public Python API.

Run settings, deadlines, and provider-context opt-in are not serialized into
projects or checkpoints.

`ExecutionOptions.deadline` is an absolute cooperative engine deadline.

## Async execution

```python
import asyncio
from datetime import datetime, timedelta, timezone

import pyarrow as pa

import calc_flow as cf


async def run() -> None:
    options = cf.ExecutionOptions(
        settings={"request": {"source": "async-example"}},
        deadline=datetime.now(timezone.utc) + timedelta(seconds=30),
    )
    heartbeat = asyncio.create_task(asyncio.sleep(0, result="event loop remained live"))
    execution = asyncio.create_task(
        cf.compute_async(
            pa.table({"a": [1, 3], "b": [2, 4]}),
            lambda t: t.select(total=t["a"] + t["b"]),
            options=options,
        )
    )
    print(await heartbeat)
    output = await execution
    if output["total"].to_pylist() != [3, 7]:
        raise RuntimeError(f"unexpected async totals: {output.to_pylist()}")
    print(output.to_pylist())
```

Blocking `compute`, `collect`, `execute`, store, and runner methods reject a
running event loop. Use
their async forms in servers and asyncio applications. `plan.execute()` checks
for a running event loop before it validates inputs or options, so that usage
error has precedence. An already-expired or crossed execution deadline raises
`calc_flow.CancelledError` after transactional rollback. Cancelling a
still-pending surrounding asyncio task instead raises
`asyncio.CancelledError`. The handler makes one terminal-state decision: if
native execution is already terminal, its result or exception remains
observable; otherwise it sends exactly one native cancellation request and
waits through repeated Python task cancellation until cleanup finishes. Once
the cancellation request is sent, the caller's `asyncio.CancelledError` wins
over any native outcome observed during that drain: a native failure landing
mid-drain is retrieved and discarded, never re-raised to the caller.

Awaiting task cancellation waits until the current native operation and
run-owned cleanup finish; no work or input payload continues detached. The
plan recovers its pre-run state before its next public operation. Deadline and
task cancellation are cooperative at safe boundaries, so neither preempts a
Python callback, DataFusion query, or other non-cooperative operation already
in progress; cleanup resumes when that operation yields. The same
`ExecutionOptions` value can be reused concurrently because each run receives
independent native cancellation state. No cancellation token is part of the
public Python API.

For executions queued behind another invocation of the same plan, the
absolute deadline keeps elapsing. Cancelling a queued invocation neither
cancels the active run nor creates partial plan state. Once a deadline or
accepted task cancellation is observed at a post-provider boundary, it wins
over that provider's error. Recovery, input, snapshot, and transaction-marker
failures that occur before the first deadline check retain their existing
precedence.

The full version is [`examples/05_async_execution.py`](../examples/05_async_execution.py).

## Symbolic declarations and static analysis

`Program.analyze(options=AnalysisOptions(portability=request))` adds immutable
query history, update, finality, ordering and consumption-edge facts. Explicit
`portability=request` on Program compilation and execution checks those facts
before reading inputs or starting a job, including preparation-cache hits.
See [query history and portability](table-engine/query-history-portability.md) for requests,
stable codes, comparison premises and proof limits.

The [expression API reference](symbolic-api.md) covers typed declarations,
`FeatureSet`, `Program`, static analysis, ordering, and the supported
batch/stream compilation shapes. Use the [expression workflow guide](symbolic-workflows.md)
with examples 09–13 and the
[event-window example](../examples/36_symbolic_event_window.py) to learn these
features. Fixed UTC tumbling/hopping aggregation uses immutable
`WindowAggregate` declarations and the existing native window operator;
see [event-window types and composition](table-engine/expressions.md#symbolic-event-time-window-aggregation).
Compiler ownership and physical sharing are described in
[symbolic compiler design](symbolic-design.md).

## Native stream connectors

Use `calc_flow.io.stream_source` to bind a registered Rust connector to a
logical table input. A source takes an exact connector identity and optional
format identity, project-v3 options, secret references, and watermark policy.
The table declaration supplies the required Arrow schema. Watermarks default
to disabled. Pass the policy in the source declaration when the graph uses
event-time progress. Every dynamic input in the same convenience stream must
use a native connector when one does. The runtime resolves connector features
and secret references before launch.

```python
import calc_flow as cf


async def read_orders(path):
    orders = cf.table_input(
        "orders", schema=[cf.Field("quantity", "int64", nullable=False)]
    )
    program = cf.Program("orders", mode="stream", outputs={"selected": orders})
    source = cf.io.stream_source(
        "file",
        "2.0.0",
        format=("parquet", "1"),
        options={"path": str(path), "format": "parquet"},
    )
    async with program.stream({"orders": source}) as results:
        async for event in results:
            print(event.name, event.table.num_rows)
```

`TableExpr.stream(source)` also accepts a native source for a single table
input. Exiting the async context settles the owned runner, including after an
early break. The results use the ordinary in-process Arrow sink and are
intended for live consumption.

While a Python source or sink callback is suspended, the runtime keeps its
task alive. A callback that stores a strong reference to its own
`StreamingJob` can keep the job running after the caller drops its reference.
Use `weakref.ref(job)` for observation or explicitly await `job.cancel_async()`
before releasing an owned job.

For external publication, bind a native sink to every logical output.
`Program.start_stream_async` takes a program with connector table inputs
and returns an owned managed `StreamingJob`. Inspect the job's delivery
status to see the effective guarantee for each physical output.

```python
async def write_orders(program, source, destination, state_directory):
    sink = cf.io.stream_sink(
        "file",
        "2.0.0",
        format=("parquet", "1"),
        options={"path": str(destination), "output": "selected"},
        delivery="exactly_once",
    )
    job = await program.start_stream_async(
        {"orders": source},
        {"selected": sink},
        checkpoint_directory=state_directory,
    )
    try:
        return await job.wait_async()
    finally:
        await job.cancel_async()
```

Export the same bindings with
`Program.to_project(sources=..., sinks=..., checkpoint_directory=...)`.
`Runtime.compile_stream_project` loads the project using its physical
binding names. Use the reloaded plan with `StreamingRunner(plan)` to resume
the same checkpoint lineage. For projects with static side inputs, bind
their data on the explicit runner. See [connector identities and features](
table-engine/connectors/README.md).

## Projects and persistence

Batch `Program` declarations can use `calc_flow.io.parquet_source`,
`csv_source`, `ndjson_source`, or `ipc_source` for local input. Bind sources
by logical name in `collect` and `collect_async`. For bounded Kafka input use
[`cf.io.kafka_history_source`](table-engine/connectors/kafka.md) with
`start_offsets` for the selected partitions.

For direct local publication, call `write_async` with a `parquet_sink`
and a stable operation ID. Export both bindings with
`Program.to_project(sources=..., sinks=..., options=options)`, using the
options from the write. When reloaded with
`Runtime.compile_batch_project`, the connector plan reports physical output
names. See [batch Parquet and receipts](table-engine/connectors/file.md#batch-parquet).

`program.to_project()` exports a validated native graph as `ProjectDocument`.
Use `mode="stream"` for stream export; operational connector, state, and delivery
settings are still explicit. Python logical aliases and live data are not saved.
[Example 14](../examples/14_project_persistence.py) shows export and reloading
through the physical `input`/`output` bindings.

`project_json_schema()` returns the generated schema as JSON text.
`validate_project_json(project_json)` takes a JSON string and returns canonical
JSON text. A project with an unsupported format version raises `ConfigError`.

Use `ProjectDocument.model_validate(data)` for a plain `dict` with
`format_version: 3`, or `ProjectDocument.model_validate_json(text)` for
serialized input. These methods raise `ProjectValidationError` for invalid
documents. Its `errors()` entries carry the engine's stable issue codes as
`type` and the failing project path as `loc`. Malformed stream Join input
reports codes such as `invalid_time_bound` and `unsupported_join_type`.
`ProjectDocument` is not
a Pydantic model: catch `ProjectValidationError` rather than Pydantic's
`ValidationError`; Pydantic-specific `include`/`exclude` dump filters are not
supported.

Project v3 selects `runtime.mode` explicitly. Stream projects carry exact
connector and format identities, non-secret options, named secret references,
watermark policy, managed state settings, and per-output best-effort,
at-least-once, or exactly-once delivery requests.
`compile_stream_project(project, runtime=...)` resolves those references
through the runtime's connector registry and secret resolver. Its returned plan
owns deferred connector bindings and project runtime/state settings, so launch
uses `StreamingRunner(plan)` without separate Python connector objects.
Stream projects may additionally declare immutable static side inputs; see
[static input declarations](projects-guide.md#static-input-declarations) for the
syntax and validation rules. `PipelineBuilder.compile_stream()` is the
graph-only path for application-owned `SourceBinding` and `SinkBinding`
values. Project JSON never embeds a connector object, credential value, or
live static payload.

`FileProjectStore` has async `create`, `put`, `get`, `list`, and `delete`
methods and explicit `*_blocking` variants. Safe JSON/YAML import/export helpers
live in `calc_flow.store`. Continuous checkpoint documents are internal to
`ManagedCheckpointRuntime`; the package has no public checkpoint-document
store.

## Exceptions

Catch the narrowest exported class: `ConfigError`, `CompileError`,
`ExecutionError`, `ProviderError`, `CheckpointError`, or `CancelledError`.
All derive from `CalcFlowError`; provider/cancellation errors are execution
errors. Continuous lifecycle failures use payload-safe
`StreamingRuntimeError`; an indeterminate manifest publication uses its
`CheckpointPublicationUnknownError` subclass. These exceptions expose only
structured category, job/epoch/phase/component identifiers, diagnostic ID,
and deterministic position fields—never connector values, cursor payloads,
paths, callback representations, or raw source chains. Project-document
validation instead raises `ProjectValidationError`, a separate `ValueError`
with structured `errors()` entries rather than a `CalcFlowError` subclass.

## More examples

See [`examples/`](../examples/README.md) and the
[cross-language inventory](examples.md) for executable programs. Run the
examples that need no external service against a prepared installation with
`JAX_PLATFORMS=cpu uv run --no-sync python scripts/run_examples.py`.
The service-backed connector read/write examples require optional native
connector features, prepared source data, and empty sink destinations;
follow the [connector setup](table-engine/connectors/README.md) before adding
`--include-services` to the runner command.
The [expression workflow guide](symbolic-workflows.md) maps the symbolic examples
to analysis, lowering, checkpoint recovery, and static inputs.

<a id="mavp-and-stochrsi"></a>

[`mavp` and `stochrsi`](array-engine/python-api.md#mavp-and-stochrsi)

## Moved sections

The following section links lead to the table engine documentation.

<a id="streaming-runner"></a>

[Streaming runner](table-engine/python-api.md#streaming-runner)
