# Table engine

[Documentation index](../README.md) · [Array engine](../array-engine/README.md)

The table engine executes typed expressions and SQL over Arrow relations.
DataFusion plans and executes SQL stages. The native streaming runtime owns
input progress, stateful operators, backpressure, and checkpoint recovery.
A table graph can include both SQL and native relational operators.

| Workload                             | Entry point                               | Guide                                              |
|--------------------------------------|-------------------------------------------|----------------------------------------------------|
| Query complete inputs                | `compute`, `Program.collect`, SQL aliases | [SQL engine](sql-engine.md)                        |
| Push incremental data on your thread | `TableExpr.session`, `Program.session`    | [Streaming engine](streaming-engine.md)            |
| Consume an owned asynchronous stream | `TableExpr.stream`, `Program.stream`      | [Continuous streaming](streaming-guide.md)         |
| Bind replayable inputs and sinks     | `StreamingRunner`, managed checkpoints    | [Streaming runner](python-api.md#streaming-runner) |

## SQL engine

Start with the [SQL engine guide](sql-engine.md) for query planning, Arrow
schemas and aliases, batch execution, stream result modes, and query controls.
Use [batch calculations](batch-guide.md) for the first finite program and
[DataFrame and SQL relations](relational-frontends.md) for the common
Python and Rust relation graph.

- [Table expressions](expressions.md) covers SQL composition, typed columns,
  row-local operations, rolling calculations, windows, and joins.
- [Query history and portability](query-history-portability.md) explains
  the analysis used to compare results across modes.
- [Snapshot SQL](snapshot-sql-native.md) covers queries over the latest
  relations or a shared application version.
- [SQL performance controls](sql-datafusion-performance.md) covers partitions,
  memory, query metrics, and the conditions for native rewrites.

## Streaming engine

Start with the [streaming engine guide](streaming-engine.md) for job ownership,
event-time progress, state limits, recovery, and delivery. Follow
[continuous streaming](streaming-guide.md) for executable applications and
the [runtime envelope](runtime-envelope.md) for the Rust wire and lifecycle
contracts behind them.

- [Connector guides](connectors/README.md) covers sources, sinks, formats,
  service setup, and transport-specific replay and delivery.
- [Table engine projects](projects.md) configures stream bindings, watermark
  policies, SQL output modes, and recoverable topologies.
- [Checkpoint operations](streaming-guide.md#checkpoints-and-recovery) covers
  restart, offline inspection, verification, backup, and upgrade rehearsal.
- [Event-time windows](streaming-guide.md#event-time-windows) and
  [bounded joins](streaming-guide.md#bounded-event-time-join) cover geometry,
  finality, and state. Further guides cover [backward ASOF](asof-join-guide.md),
  [analytic OVER](bounded-analytic-over.md), [DISTINCT](bounded-global-distinct.md),
  and [order and top-k](bounded-global-ordering.md).
- [Warm-state streaming performance](warm-stream-performance.md) and
  [table benchmarks](benchmarks.md) describe the measured execution boundaries.

## APIs and implementation

- [Python API](python-api.md) covers Arrow inputs, reusable programs, SQL,
  asynchronous results, stream sessions, explicit runners, and scalar UDFs.
- [Rust API](rust-api.md) covers table operators, stream compilation, sessions,
  and recovery.
- [Architecture](architecture.md) describes finite execution, continuous
  execution, state and delivery.
- [Table expression compiler](compiler.md) explains schema planning, stage
  lowering, shared state, and physical bindings.
- [Expression workflows](workflows.md) links complete programs and their
  checked outputs.
- [Array and table operator contracts](../array-engine/operators.md#table-counterparts)
  describes comparable calculations and their input and result rules.
