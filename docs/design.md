# Calc Flow design and architecture

[Documentation](README.md) / 4.1 Architecture

Calc Flow's application API is Python: immutable expressions, Arrow convenience
execution, composable SQL and Python functions, owned async stream results,
reusable programs, and explicit integrations. Rust is the internal
runtime and owns table computation, plans, stream state, and recovery. PyO3 joins
those layers, and connectors are trusted implementations behind capability
gates. There is one table runtime.

This document explains component ownership and end-to-end design. Use the
[getting-started guide](getting-started.md) for installation, the
[streaming guide](table-engine/streaming-guide.md) for continuous jobs, and the
[API reference](api-reference.md) for exact public names.

On this page:

- [System map](#system-map)
- [Stable contracts](#stable-contracts)
- [Data model](#data-model)
- [Batch path](table-engine/architecture.md#batch-path)
- [Streaming path](table-engine/architecture.md#streaming-path)
- [Stateful windows](table-engine/architecture.md#stateful-windows)
- [Stateful stream join](table-engine/architecture.md#stateful-stream-join)
- [Bounded backward ASOF Join](table-engine/architecture.md#bounded-backward-asof-join)
- [Rolling windows](table-engine/architecture.md#rolling-windows)
- [Cross-section groups](table-engine/architecture.md#cross-section-groups)
- [Checkpoint transaction](table-engine/architecture.md#checkpoint-transaction)
- [Delivery model](table-engine/architecture.md#delivery-model)
- [Project and registry design](#project-and-registry-design)
- [Python boundary](table-engine/architecture.md#python-boundary)
- [Failure, cancellation, and diagnostics](table-engine/architecture.md#failure-cancellation-and-diagnostics)
- [Extension choices](#extension-choices)

## System map

```text
Python application -> expressions / Program -> lowering -> PyO3 ─┐
                                                                │
Rust runtime extensions ─────────────────────────────────────────┤
                                                                v
                                                native graph compiler
                                                                │
                                                batch plan / stream plan
                                                                │
                                                DataFusion / stream runner
                                                                │
                                         connectors + state + checkpoints
```

| Component              | Owns                                                                        | Does not own                                      |
|------------------------|-----------------------------------------------------------------------------|---------------------------------------------------|
| `calc-flow`            | `Batch`, graph compile, DataFusion, plans, runners, state, manifests        | Transport-specific clients or browser UI          |
| `calc-flow-python`     | PyO3 classes and async bridges                                              | Alternative execution semantics                   |
| `python/calc_flow`     | Expression API, convenience execution, lowering, integrations               | Serialized executable code                        |
| `calc-flow-connectors` | Batch and stream transports, format codecs and publication protocols        | Graph compilation or job supervision              |

## Stable contracts

Four contracts connect the system:

1. `Batch` is the immutable data envelope passed through graphs and runners.
2. `ProjectSpec` format v3 is the strict data-only persisted configuration.
3. `BatchExecutionPlan`, `BatchConnectorPlan`, and `StreamExecutionPlan`
   have deterministic fingerprints. A [finite connector plan](table-engine/projects.md#batch-projects-and-connector-bindings)
   includes the source and any sink in its fingerprint.
4. Managed checkpoints use manifest v4. The `job_kind` identifies a runner or
   durable session. Direct state transactions use the public
   `CheckpointManifest` v3 contract.

The graph configuration never contains a Python callable, Rust trait object,
import path, credential value, or serialized operator instance. A project
selects trusted registrations by exact provider, name, and version.

## Data model

A table `Batch` contains Arrow record batches. DataFusion executes SQL and
general expressions. Supported table operations operate directly on Arrow.
An array `Batch` carries a native array or a payload from an explicitly
registered provider. A read-only NumPy array is one such payload.
Table-to-array conversion is explicit: `table_matmul` provides a batch bridge,
and supported symbolic matrix segments provide a table-attachment bridge in
batch and stream plans. See [symbolic compiler design](symbolic-design.md).

Ports declare name, batch kind, whether an input is required, and optionally an
exact Arrow schema. Compilation rejects missing endpoints, incompatible kinds
or schemas, multiple writers to one input, invalid UDF references, cycles, and
ambiguous graph inputs or outputs before execution begins.

Caller-owned tables, arrays, mappings, sequences, and JSON values are treated
as read-only. Python adapters copy configuration at entry, and core plans own
immutable snapshots of registries and engine configuration.

## Project and registry design

Project v3 stores graph nodes and edges, batch or stream runtime options,
connector bindings, format identities, named secret references, bounded state
settings, and delivery requests. JSON is canonical storage; YAML is a safe
import/export representation. Unknown fields and duplicate JSON keys fail.

Registries are the trust boundary:

- `UdfRegistry` resolves exact native DataFusion scalar UDF references;
- `ProviderRegistry` resolves lifecycle-specific external operator factories;
- `ConnectorRegistry` resolves transport and format factories;
- secret resolvers turn named references into values only when a connector
  opens.

Catalog and capability APIs expose safe metadata, not callback objects,
credential values, cursor payloads, or connector state.

## Extension choices

- Compose application calculations through Python expressions, SQL, and
  reusable `pipe` functions; use explicit UDF/provider registrations for
  trusted runtime extensions.
- Extend the internal runtime with `ExpressionOperator`, `SqlOperator`, or a
  trusted native scalar UDF; see the [Rust runtime reference](rust-api.md).
- Add non-table bounded computation through a registered batch or stream
  operator factory.
- Add a transport through `calc-flow-connectors` and a capability descriptor;
  keep credentials behind secret references.

The main design rule is simple: configuration is inert data, trusted code is
registered out of band, compilation freezes identity, and runners own every
stateful lifecycle.

## Moved sections

The following section links lead to the table engine documentation.

<a id="batch-path"></a>

[Batch path](table-engine/architecture.md#batch-path)

<a id="streaming-path"></a>

[Streaming path](table-engine/architecture.md#streaming-path)

<a id="stateful-windows"></a>

[Stateful windows](table-engine/architecture.md#stateful-windows)

<a id="stateful-stream-join"></a>

[Stateful stream join](table-engine/architecture.md#stateful-stream-join)

<a id="bounded-backward-asof-join"></a>

[Bounded backward ASOF Join](table-engine/architecture.md#bounded-backward-asof-join)

<a id="rolling-windows"></a>

[Rolling windows](table-engine/architecture.md#rolling-windows)

<a id="cross-section-groups"></a>

[Cross-section groups](table-engine/architecture.md#cross-section-groups)

<a id="checkpoint-transaction"></a>

[Checkpoint transaction](table-engine/architecture.md#checkpoint-transaction)

<a id="delivery-model"></a>

[Delivery model](table-engine/architecture.md#delivery-model)

<a id="python-boundary"></a>

[Python boundary](table-engine/architecture.md#python-boundary)

<a id="failure-cancellation-and-diagnostics"></a>

[Failure, cancellation, and diagnostics](table-engine/architecture.md#failure-cancellation-and-diagnostics)
