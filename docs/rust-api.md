# Shared Rust runtime and extension reference

[Documentation](README.md) / 3.4 Rust runtime reference

The `calc-flow` crate implements Calc Flow's internal runtime. This reference
is for runtime contributors and extension authors working with native batches,
operators, graph plans, runners, stores, and checkpoints. The application API is
[Python expressions](python-api.md); Rust exports, traits, and package names remain
available for native integration. Native execution needs no Python process.

On this page:

- [Typed DataFrame and SQL relations](table-engine/relational-frontends.md#rust)
- [Build and document](#build-and-document)
- [Native array storage](array-engine/rust-api.md#native-array-storage)
- [Native array reductions](array-engine/rust-api.md#native-array-reductions)
- [Native exponential averages](array-engine/rust-api.md#native-exponential-averages)
- [Native rolling mean](array-engine/rust-api.md#native-rolling-mean)
- [Native rolling standard deviation](array-engine/rust-api.md#native-rolling-standard-deviation)
- [Owned native sequence state](array-engine/rust-api.md#owned-native-sequence-state)
- [Checkpointed native array sequences](array-engine/rust-api.md#checkpointed-native-array-sequences)
- [Native elementwise arrays](array-engine/rust-api.md#native-elementwise-arrays)
- [Packed matrices and axes](array-engine/rust-api.md#packed-matrices-and-axes)
- [Native RSI and ATR](array-engine/rust-api.md#native-rsi-and-atr)
- [Native MACD components](array-engine/rust-api.md#native-macd-components)
- [Native array batch provider](array-engine/rust-api.md#native-array-batch-provider)
- [Prepared native graphs](array-engine/rust-api.md#prepared-native-array-graphs)
- [Native table/array bridge](array-engine/rust-api.md#native-tablearray-bridge)
- [Expression pipeline](table-engine/rust-api.md#expression-pipeline)
- [SQL operators](table-engine/rust-api.md#sql-operators)
- [Snapshot SQL](table-engine/rust-api.md#snapshot-sql)
- [Rolling windows](table-engine/rust-api.md#rolling-windows)
- [Cross-section statistics](table-engine/rust-api.md#cross-section-statistics)
- [Late-row policy contract](table-engine/rust-api.md#late-row-policy-contract)
- [Bounded backward ASOF Join](table-engine/rust-api.md#bounded-backward-asof-join)
- [Stream compilation and continuous runtime](table-engine/rust-api.md#stream-compilation-and-continuous-runtime)
- [Caller-driven stream sessions](table-engine/rust-api.md#caller-driven-stream-sessions)
- [Batches](#batches)
- [UDFs and external providers](#udfs-and-external-providers)
- [Continuous execution and recovery](table-engine/rust-api.md#continuous-execution-and-recovery)
  - [Runner checkpoint identity preflight](table-engine/rust-api.md#runner-checkpoint-identity-preflight)
- [Projects and stores](#projects-and-stores)
- [Errors and cancellation](#errors-and-cancellation)

## Build and document

The [Rust package quickstart](../crates/calc-flow/README.md) covers Cargo
dependencies, the MSRV, and a native calculation. Crates.io releases follow
the checks in the [release guide](rust-release.md).

Work from the repository root for the current native runtime and its examples.
Choose focused local checks under [Verification](../AGENTS.md#verification);
the full crate commands are:

```bash
cargo test -p calc-flow --all-targets
RUSTDOCFLAGS="-D warnings" cargo doc -p calc-flow --no-deps
```

## Batches

- `Batch::table(Vec<RecordBatch>, BatchMetadata)` creates an Arrow table batch.
- `Batch::external(Arc<dyn ExternalPayload>, BatchMetadata)` creates an
  explicitly registered external-provider batch.
- `Batch::static_array_snapshot()` returns `Some(StaticArraySnapshot)` only for
  an engine-latched static array. It makes one detached `O(rank + bitmap +
  non-null values)` copy with read-only backend, dtype, shape, null-bitmap, and
  compact-value accessors; tables and general external arrays return `None`.
  `StaticArraySnapshot` and `StaticArrayValues` are non-exhaustive, deliberately
  non-`Clone`/non-`Debug`, and preserve `Send + Sync + Unpin` plus unwind-safe
  auto traits.
- `Batch::kind`, `num_rows`, `metadata`, `table_payload`, and
  `external_payload` expose immutable observations.
- `Batch::with_metadata` returns a new envelope.

`BatchMetadata::new(source, sequence, attributes)` validates the source and stores
JSON-compatible attributes. Its sequence is descriptive batch metadata and is
independent of continuous source cursors and checkpoint epochs.

Python static placement creates this snapshot once per static input inside a
blocking worker and caches only the provider-owned batch after successful
placement and a post-worker cancellation check. The transient peak may include
the engine latch, snapshot carriers, Python host list, NumPy storage, and JAX
result simultaneously. `static_placement_bytes` counts only the logical
provider transfer, not that peak memory or the internal snapshot copy.

## UDFs and external providers

Create an application-owned `UdfRegistry`, register native DataFusion scalar
UDFs, then compile against `registry.snapshot()`. Operators hold serializable
`UdfReference` values; they never own source code or import paths.

`ProviderRegistry` binds `ExternalOperatorSpec` values to trusted
`BatchOperatorFactory` and `StreamOperatorFactory` implementations through
separate `register_batch`/`resolve_batch` and `register_stream`/`resolve_stream`
paths. External provider state and payloads must satisfy Rust's `Send + Sync`
boundaries.

An external `StreamOperator` reports its proof through `lifecycle()`. The
default is `StreamOperatorLifecycle::Unproven`. A trusted factory may return
`StreamOperatorLifecycle::Stateless` only when the operator owns no checkpoint
state; its `microbatch_invariant` flag must also be true so splitting or
combining input micro-batches cannot change the output rows.

Stream planning keeps lifecycle proof and checkpoint capability distinct.
`PipelineBuilder::add_node` classifies a proven external stateless operator as
`Stateless`, and `compile_stream` revalidates its lifecycle proof. The
stateless proof keeps `deterministic` and `replay_safe` separate: best-effort
and at-least-once plans may compile without those two claims, but a plan
requesting exactly-once delivery rejects the provider unless both are true.
Operators classified as `CheckpointedStateful` instead qualify through their
positive checkpoint state version and do not need a stateless lifecycle claim.

An `Unproven` external operator is not rejected merely by `compile_stream`, so
ordinary plan construction retains the existing two-stage contract. If a
`StreamingRunner` is configured with a checkpoint runtime, job admission
rejects that operator before any connector opens. Exactly-once delivery
requires a checkpoint runtime, so an unproven operator cannot be admitted on
that route either.

## Projects and stores

`ProjectSpec` is the strict v3 data model. Use `validate_project` for a
`ValidationReport`, `compile_project` for a `BatchExecutionPlan`, and
`project_json_schema` for the generated schema. A SQL operator's optional
`aggregate_output` accepts `"snapshot"` or `"changelog"`; omission defaults to
snapshot, and canonical serialization omits that default. Changelog participates
in node configuration and semantic identity. See
[SQL aggregate output](table-engine/projects.md#sql-aggregate-output).

`FileProjectStore` is the public async atomic local project store. Project JSON
is canonical; YAML is safe import/export only. Continuous recovery storage is
owned by `ManagedCheckpointRuntime`, while `LocalStateBackend` and
`CheckpointManifest` expose the data-only v3 state contract. Print the
canonical project schema with
[`crates/calc-flow/examples/export_schema.rs`](../crates/calc-flow/examples/export_schema.rs).

## Errors and cancellation

Public operations return `calc_flow::Result<T>`. `CalcFlowError` defines typed
variants for invalid arguments/documents, compilation errors,
execution/provider failures, checkpoint errors, I/O paths, cancellation,
closed stream edges, and private runtime task-panic capture. Private capture
keeps `TaskPanicked.message` valid UTF-8 and at most 1,024 bytes including its
ellipsis; non-string panic payloads use a fixed message. Fallible
`ManagedCheckpointRuntime`, `StreamingRunner`, and `StreamingJob` operations
expose only `CalcFlowError::Streaming(StreamingError)`; contained panics use
`StreamingErrorCategory::TaskPanicked` and retain neither the internal task ID
nor the panic message. `StreamSession` calls instead return ordinary
`CalcFlowError` values and report contained operator panics as
`CalcFlowError::Operator`; see
[caller-driven stream sessions](table-engine/rust-api.md#caller-driven-stream-sessions).

`ExecutionOptions` carries cancellation/deadline controls. Operators receive a
`RunContext` and must check cancellation at safe work boundaries.
`RunContext::settings()` returns the immutable run settings and
`RunContext::deadline()` returns the optional absolute UTC deadline by
reference, allowing providers to observe the authoritative run context without
duplicating it.

## Moved sections

The following section links lead to the table engine documentation.

<a id="stream-compilation-and-continuous-runtime"></a>

[Stream compilation and continuous runtime](table-engine/rust-api.md#stream-compilation-and-continuous-runtime)

<a id="caller-driven-stream-sessions"></a>

[Caller-driven stream sessions](table-engine/rust-api.md#caller-driven-stream-sessions)

<a id="continuous-execution-and-recovery"></a>

[Continuous execution and recovery](table-engine/rust-api.md#continuous-execution-and-recovery)

<a id="runner-checkpoint-identity-preflight"></a>

[Runner checkpoint identity preflight](table-engine/rust-api.md#runner-checkpoint-identity-preflight)
