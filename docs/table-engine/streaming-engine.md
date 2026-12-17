# Streaming engine

[Table engine](README.md) · [SQL engine](sql-engine.md) · [Streaming walkthroughs](streaming-guide.md)

The streaming engine executes a schema-checked graph over successive Arrow
batches. Row-local stages can produce output as batches arrive. Stateful stages
use operator-specific time and completion rules to decide which results are
ready. A runner can also persist a consistent cut through the graph so a new job
can resume from it.

- [Choose an execution entry point](#choose-an-execution-entry-point)
- [Compile and start a job](#compile-and-start-a-job)
- [Follow messages and event time](#follow-messages-and-event-time)
- [Understand state and output](#understand-state-and-output)
- [Bound work and read status](#bound-work-and-read-status)
- [Checkpoint, recover, and prove delivery](#checkpoint-recover-and-prove-delivery)

## Choose an execution entry point

| Entry point                            | Ownership and scheduling                                       | Use for                                                            |
|----------------------------------------|----------------------------------------------------------------|--------------------------------------------------------------------|
| `TableExpr.session`, `Program.session` | Caller's thread drains each push through one compiled graph    | Local rolling and other admitted graphs with one dynamic input     |
| `TableExpr.stream`, `Program.stream`   | An async context owns the native job and its one result reader | Processing async or materialized inputs and consuming Arrow output |
| `StreamingRunner`                      | An explicit job owns sources, operators, sinks, and recovery   | Connector lifecycle, delivery proofs, and durable replay           |

A table session accepts Arrow batches and returns the rows emitted by each
`push`, `advance`, or `finish`. An empty result can mean data is still open
at the current watermark. `finish` ends the input and flushes the graph.
`close` releases state and discards open rows. The admitted table graph
supports rolling and cross-section features, row-local expressions, and
union. SQL, joins and event-time window aggregates use the async stream
or runner path. Sessions
support explicit capture with managed storage. The caller owns the input
position and resumes by providing later batches. [Session API](python-api.md#stream-sessions)

An async stream compiles and starts on entry to `async with`. Its iterator
yields tables for a single output or named `StreamOutput` events for a
`Program`. Exiting the context settles source and job cleanup, including
when the consumer stops early. For ordinary async iterables, the default is
checkpointing off and the iterable has no durable replay cursor.
[Streaming results](python-api.md#streaming-results)

An explicit runner starts a compiled plan with bound sources and sinks.
`StreamingJob` gives the application checkpoint, status, graceful shutdown,
cancellation, and terminal result operations. When using managed storage, the
runner owns the recovery protocol for those bindings.
[Connector and runner walkthrough](streaming-guide.md#explicit-connectors-and-recovery)

Run [the session example](../../examples/37_stream_session.py) to see a two-row
rolling mean emit `[10.0, 11.0]` on the first push, no rows on the second push,
and `[13.5]` on finish. Reopening a checkpoint before finish also returns
`[13.5]`. In [the async pipeline example](../../examples/33_streaming_pipeline.py),
the consumer receives three rows while the source remains open, then exits
the context to settle the source.

## Compile and start a job

A stream declaration lowers to a `StreamExecutionPlan`. Compiling checks
node and port compatibility, graph topology, exact schemas where declared,
operator admission, and requested output guarantees. The plan records stable
binding and node identities. Examples include native Arrow expression,
rolling, cross-section, window, and join stages, along with admitted relational
and DataFusion SQL stages. Batch and stream compilation apply their own
admission rules to the declaration. Use `Program.analyze()` to inspect
history, update, ordering, and finality requirements.
[Query history and portability](query-history-portability.md)

Before any source or sink opens, runner preflight checks the complete
binding set, source schema and capability declarations, initial edge budgets,
operator checkpoint capabilities, and each requested delivery route. It
freezes connector capabilities for the job. Connector-backed restore
validates the selected manifest, restores state and cursors, and finishes
the sink recovery decisions before releasing the data gate.

```mermaid
flowchart LR
    S["Source and bounded prefetch"] -->|"Ordered edge"| O["Operator and retained state"]
    O -->|"Ordered edge"| T["Next operator or sink"]
    P["Job progress driver"] --> S
    C["Checkpoint coordinator"] --> S
    O -->|"State at aligned cut"| C
    T -->|"Sink pre-commit evidence"| C
    C --> M["Durable manifest"]
```

In the usual runner path, a source pump keeps one poll in flight and hands
events to an ordered source task. A logical operator task owns each retained
state instance, and a sink task owns each graph output. An operator task
initializes its own DataFusion runtime when SQL or expression work requires
one. Fan-out shares immutable Arrow payload buffers, and each output edge
applies its capacity independently. A slow sink can backpressure upstream.
An admitted single-source chain of Rolling, CrossSection, Expression, or
native array sequence nodes can drain inline in the source task when running without
checkpointing or restore. It still uses logical task identities and bounded
sink delivery. [Task and state contracts](runtime-envelope.md#operator-tasks-and-barrier-alignment)

## Follow messages and event time

Each edge has one ordered sequence containing both payloads and control
messages. The Rust runtime uses `StreamMessage` and constructs control
messages from validated source events and job progress.

| Message      | Role                                                                                    |
|--------------|-----------------------------------------------------------------------------------------|
| `Data`       | An immutable `Batch`. Runtime source identity and sequence identify the accepted input. |
| `Watermark`  | A monotone event-time progress value in UTC microseconds.                               |
| `Idle`       | Temporarily withdraws an ingress from ordinary watermark minima. It remains live.       |
| `Barrier`    | Delimits one checkpoint epoch on each live path.                                        |
| `EndOfInput` | Permanently closes an ingress. Operators flush after all ingresses end.                 |

Event time comes from declared Arrow timestamps. Sequence columns can
disambiguate equal timestamps when a temporal operator requires a total
order. For an ordinary iterable with declared `event_time`, the default
validates non-null, nondecreasing arrival timestamps across the source.
After a batch raises the maximum, the runtime puts
`max_seen - 1 microsecond` behind that batch on the same edge. The latest
timestamp stays open so equal timestamps can continue into later batches.
Ordinary inputs without declared event time default to disabled watermarks.

Use `SourceProvidedWatermarks` when the connector supplies progress,
`BoundedOutOfOrderness` when arrival delay has a bound, or
`DisabledWatermarks` on an admitted path that can run without event-time
progress. A bounded policy with a zero emission interval generates progress
behind advancing data, while a positive interval uses a timer. A combining
node typically uses the minimum among active ingresses. An idle ingress can
resume on data or a legal watermark, with its later rows subject to the
operator's late policy. ASOF has stricter finality. An idle input's last
watermark still holds back its frontier, and both inputs must pass a left
row's timestamp or end before the row is final.
[Watermark policies](streaming-guide.md#watermark-policies) · [ASOF progress](asof-join-guide.md#watermarks-idle-and-late-input)

For an operator that closes windows on watermarks, progress first triggers
the close and emits the ready rows, then the runtime forwards progress. An
event-time window assignment is late once the current input watermark reaches
its window end. Late handling belongs to the operator. Rolling and
cross-section can route diagnostic rows to an explicitly consumed late
branch. A hopping window drops the closed assignments of a late row and can
still accept its open assignments. Each operator defines its own treatment
of null timestamps. [Late rows](streaming-guide.md#route-late-rows)

## Understand state and output

Read the output contract before deciding how to consume a stream. State shape
and update semantics vary by operator.

| Calculation                | Retained state and output                                                                                     |
|----------------------------|---------------------------------------------------------------------------------------------------------------|
| Row-local maps and filters | Evaluate current rows and produce batch-local results.                                                        |
| Rolling and cross-section  | Keep entity history or pending cross-sections and publish the rows ready at progress.                         |
| Fixed event-time windows   | Maintain accumulators per window and group. Emit final closed windows.                                        |
| Bounded Join and ASOF      | Retain eligible rows on both inputs. Matches, finalization, and eviction follow operator-specific time rules. |
| Bounded final relations    | Keep the admitted finite history or bounded selection until the declared cutoff, typically all-source EOF.    |
| Streaming SQL aggregates   | Emit cumulative snapshots by default. Admitted compact aggregates can emit changelog updates when configured. |
| `snapshot_sql`             | Store the latest complete relation per alias and recompute on replacement after all aliases initialize.       |
| `aligned_snapshot_sql`     | Buffer complete relations by `cut_id` and emit a result when every alias supplies the same version.           |

[Fixed event-time windows](relational-frontends.md#fixed-utc-event-windows)
use UTC time geometry. If trades at seconds 5, 35, 59, and 60 arrive for
one symbol, a watermark at the one-minute boundary closes the first three
trades together. The trade exactly at the boundary belongs to the next
minute. [The minute-bar example](../../examples/36_symbolic_event_window.py)
checks counts, volume, and average price across both minutes and publishes
two outputs from one window state owner.

Native ordered rolling can reuse immutable Arrow buffers and run on typed
columns directly. Eligible inputs can split numeric work by whole entities
while retaining each entity's arithmetic order. The general path handles
other admitted order and type combinations. Bounded Join and ASOF retain
Arrow runs and use row locators to materialize the selected matches.
[Execution paths](runtime-envelope.md#execution-paths) · [Bounded Join](streaming-guide.md#bounded-event-time-join)

An ordinary append SQL stage with `SUM` emits `1` for a first input `[1]`
and `6` after a second input `[2, 3]`. Both values are snapshots of the
cumulative result. The second value replaces the first in a snapshot
consumer. A compact accumulator can produce these snapshots without
retaining historical input, while supported changelog mode changes what
the sink receives. Review the selected mode and budgets before wiring a
consumer. [SQL query and update modes](sql-engine.md) · [Batch and stream SQL example](../../examples/29_sql_stream_switch.py)

## Bound work and read status

`EdgeBudget(max_rows=R, max_bytes=B)` limits queued envelopes and charged
rows independently to `R`, and charged bytes to `B`. Controls and zero-row
data still occupy envelope slots. A single oversized message fails before
enqueue. When an edge fills, the upstream send awaits capacity. Pressure
flows from the sink through operator sends and source prefetch. Async
`StreamResults` also has a bounded result queue. A caller-driven session
checks each envelope's budget as it drains synchronously, and a single
push can return several chunks. [Runtime tuning](streaming-guide.md#runtime-tuning-and-backpressure)

Edge accounting, retained operator state, DataFusion execution memory,
and checkpoint persistence each have separate limits. For example,
`sql_state_budget` tracks cumulative admitted input for aggregate SQL,
while `sql_compact_state_budget` bounds compact owned state and requires
that each aggregate SQL node admit the compact path. `sql_snapshot_state_budget`
bounds retained replacement relations, [pending cuts](streaming-guide.md#version-aligned-snapshot-sql),
and candidate state. These numbers
describe their respective resources. Process memory also includes execution
workspace, connector buffers, and outputs the application keeps.

`job.status()` reports requested and effective delivery per output, task
states, progress, per-edge accounting, operator metrics, and checkpoint
phase. For a stalled result, compare the source and operator watermarks
with the expected closing coordinate. If progress has advanced but a
sink is saturated, check its edge and handler wait times. Operator
`processing_duration_micros` includes send waits, and the watermark
duration is one subset of that total. These elapsed durations describe
job behavior, including scheduling and waiting. Status carries bounded
diagnostics and excludes row data, connector secrets, and cursor payloads.
[Status and metrics](runtime-envelope.md#status-and-metrics)

## Checkpoint, recover, and prove delivery

Periodically, or on an explicit checkpoint request, the coordinator cuts
source admission at accepted positions and sends a barrier at the chosen
epoch. A multi-input operator pauses the ingress that received a barrier
while the other live ingresses reach the same cut. Its snapshot captures
retained state and progress at alignment. Transactional and qualifying
epoch-idempotent sinks pre-commit at the cut. The runtime publishes the
v4 manifest before committing the recorded sink decisions. An explicit
checkpoint request completes after those decisions settle.

The runner validates each published manifest in the lineage and selects the
highest complete epoch. A corrupt or incompatible manifest stops recovery.
Before releasing the data gate, the runner checks the semantic plan
fingerprint, binding and participant identities, state versions, and
persisted objects. Sources resume at their recorded next unread positions.
A published decision can require sink recovery even when the earlier job did
not report completion.
A terminal checkpoint records the drained graph. Resuming a compatible
terminal manifest settles sinks and returns completion without rereading
ended sources or re-emitting final rows. [Manifest and recovery](runtime-envelope.md#manifest-publication-and-recovery)

Compare `wait_async()`, which observes the running job, with
`shutdown_async()`, which stops admission and drains the accepted prefix,
and `cancel_async()`, which settles resources without promising a drain.
Use the status and terminal outcome to distinguish application failure,
cancellation, and a required recovery action.
[Job lifecycle](streaming-guide.md#job-lifecycle)

Delivery is scoped to one graph output. Exactly-once requires managed
checkpoints, a lossless and exactly replayable source on each relevant
route, deterministic restorable operators, and transactional or qualifying
epoch-idempotent sinks. Preflight rejects an incompatible exactly-once
request before connector lifecycle work. A compatible checkpointed
at-least-once route with an ordinary sink may redeliver rows beyond the
last durable cut. Inspect the effective proof in job status. Any runnable
checkpoint-disabled output has effective best-effort delivery.
[Delivery requirements](streaming-guide.md#delivery-requirements)

Run [the managed recovery example](../../examples/10_symbolic_streaming_recovery.py)
for a checkpoint during rolling calculation. It verifies that restore reads
from the recorded cursor and produces the expected result across the restart.
The [checkpoint walkthrough](streaming-guide.md#checkpoints-and-recovery)
also covers offline inspection, verification, export, and upgrade rehearsal.
