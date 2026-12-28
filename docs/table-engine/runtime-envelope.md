# Stream message envelope

[Table engine](README.md) / [Streaming engine](streaming-engine.md)

This internal-runtime and extension reference describes the Rust contract beneath
Calc Flow's Python application API. Expression `Program.compile_stream` and
explicit graph/project compilation reach this same runtime; Python convenience
batch collection does not create a stream or alter its recovery protocol.

The Rust core moves stream traffic on one typed message: `StreamMessage`.
Each stream edge carries a single ordered sequence of data and control
messages from one producer to one consumer. This document is the normative
contract for that envelope: the message type, its typed `EventTime` and
`Epoch` values, the job and operator contexts, the emission boundary stream
operators see, the compiled stream plan, and the delivery invariants the
runtime guarantees today. The source-driven runtime is public through the
crate-root `StreamingRunner` and owning `StreamingJob`; control construction,
checkpoint coordination, supervision, and reaper ownership remain internal
implementation details. The crate-root `StreamSession` drives admitted plans
from the caller's thread instead; see
[caller-driven sessions](#caller-driven-sessions).

The public facade lives in `crates/calc-flow/src/continuous.rs`. Its runtime
implementation lives in `crates/calc-flow/src/runtime/streaming/` (the message,
bounded channel, job and task contexts, whole-job preflight, source, operator,
and sink tasks, the job-scoped progress driver, checkpoint coordinator,
supervisor, internal runner/reaper, caller-driven session, metrics, and soak),
`crates/calc-flow/src/state/` (internal v4 runner and session manifests,
native source-history handles, segments, state backends, and manifest persistence),
`crates/calc-flow/src/time/` (event time and epoch),
`crates/calc-flow/src/operator/stream.rs` (the operator traits and public
in-memory collector), `crates/calc-flow/src/operator/window.rs` (window
declarations and execution), and `crates/calc-flow/src/pipeline/stream.rs`
(the compiled stream plan). For a component overview, read
[table architecture](architecture.md). For application usage, follow
the [streaming guide](streaming-guide.md).

The public surface splits operators and plans by lifecycle. `BatchOperator`
and `BatchExecutionPlan` run finite one-shot graphs; `StreamOperator` and
`StreamExecutionPlan` compile continuously running graphs. On both sides,
`Batch` remains the public data envelope: raw tables and arrays never cross
a graph, plan, or runner boundary.

On this page:

- [`StreamMessage`: one message per edge](#streammessage-one-message-per-edge)
- [`EventTime`](#eventtime)
- [`Epoch`](#epoch)
- [Job and operator context](#job-and-operator-context)
- [The operator emission boundary](#the-operator-emission-boundary)
- [Stream plan compilation](#stream-plan-compilation)
- [Job preflight](#job-preflight)
- [Source tasks and accepted positions](#source-tasks-and-accepted-positions)
- [Operator tasks and barrier alignment](#operator-tasks-and-barrier-alignment)
- [Sink tasks](#sink-tasks)
- [Checkpoint coordination](#checkpoint-coordination)
- [Manifest publication and recovery](#manifest-publication-and-recovery)
- [Terminal recovery](#terminal-recovery)
- [Cancellation and ownership](#cancellation-and-ownership)
- [Caller-driven sessions](#caller-driven-sessions)
- [Status and metrics](#status-and-metrics)
- [Execution paths](#execution-paths)
- [Progress and replay](#progress-and-replay)
- [Window state and storage](#window-state-and-storage)
- [Public and private surfaces](#public-and-private-surfaces)

## `StreamMessage`: one message per edge

`StreamMessage` is the single ordered message carried by one stream edge. Its representation is private; the variants are:

| Variant      | Payload     | Contract meaning                                                     |
|--------------|-------------|----------------------------------------------------------------------|
| `Data`       | `Batch`     | One immutable data batch; the only variant public callers construct. |
| `Watermark`  | `EventTime` | An event-time progress estimate.                                     |
| `Barrier`    | `Epoch`     | A checkpoint barrier carrying its epoch.                             |
| `Idle`       | —           | Marks its ingress idle; excluded from watermark progress only.       |
| `EndOfInput` | —           | Terminates its ingress permanently.                                  |

The data variant wraps one immutable `Batch`. Fan-out clones share the
payload: cloning a message clones the handle, not the Arrow buffers.

Control messages are created only through crate-private constructors.
`StreamMessage::data` is the only public constructor, so operators, sources,
and other public consumers cannot forge, suppress, or reorder control; the type system, not a runtime check, enforces this. Validation of
control values — watermark monotonicity and epoch consistency — belongs to
the runtime paths that construct and enqueue them and runs before enqueue,
before any downstream side effect. On coordinated jobs, the job-scoped
progress driver validates source-provided watermark monotonicity and owns
generated watermark/timer ordering. A generated policy with a positive emit
interval publishes on a phase-anchored timer. A zero interval arms no watermark
timer; the driver evaluates the generated watermark in the same drain step as
each data batch and enqueues it behind that batch on the same source route
only when the observed maximum advances. The direct single-source path performs
that monotonicity check in its source task before fan-out. A checkpoint-enabled job validates the
single-flight epoch at its source cut, operator alignment, sink pre-commit,
manifest publication, and sink finalization boundaries. An internal job path
started without checkpoint wiring still fails closed if it receives a barrier.

Inspection goes through the message kind and typed accessors:

| Accessor            | Returns             | Meaning                                                |
|---------------------|---------------------|--------------------------------------------------------|
| `kind()`            | `StreamMessageKind` | The message kind, for inspection and routing.          |
| `as_data()`         | `Option<&Batch>`    | The data payload, when this is a data message.         |
| `as_watermark()`    | `Option<EventTime>` | The watermark value, when this is a watermark message. |
| `as_barrier()`      | `Option<Epoch>`     | The barrier epoch, when this is a barrier message.     |
| `is_idle()`         | `bool`              | Whether this message marks its ingress idle.           |
| `is_end_of_input()` | `bool`              | Whether this message terminates its ingress.           |

The `Debug` implementation shows kinds and typed business values only. Row
payloads, batch metadata, and attributes — which may carry secrets — never
appear in diagnostics.

## `EventTime`

`EventTime` is a newtype over a signed 64-bit integer counting microseconds
since the Unix epoch (1970-01-01T00:00:00Z), always UTC. Ordering is
total across pre- and post-epoch values. Public APIs never expose a bare
`i64` timestamp; they expose `EventTime` or its exact serialized
microsecond value. Serialization stores the exact microsecond count, so
durable representations round-trip losslessly.

Arrow timestamp columns import through `EventTime::import_timestamp`, which
selects the conversion by the column's time unit; `EventTime::export_timestamp`
produces one Arrow timestamp unit back:

| Arrow unit      | Import to `EventTime`                    | Export from `EventTime`    |
|-----------------|------------------------------------------|----------------------------|
| `timestamp(s)`  | multiply by 1,000,000, checked           | divide by 1,000,000, floor |
| `timestamp(ms)` | multiply by 1,000, checked               | divide by 1,000, floor     |
| `timestamp(us)` | exact identity                           | exact identity             |
| `timestamp(ns)` | divide by 1,000, floor (cannot overflow) | multiply by 1,000, checked |

Checked conversions fail with `CalcFlowError::InvalidArgument`; import
errors name the offending column, and silent wrap is forbidden.

Every conversion that produces a coarser representation from a finer value
floors toward negative infinity — one uniform direction with no per-call-site
choice. For example, `-1,500 ns` imports to `-2 µs`, `1,999 ns`
imports to `1 µs`, and exporting `-1 µs` to seconds yields `-1 s`, not
`0 s`. Flooring never moves a row into a later window and keeps watermark
progress estimates conservative.

An Arrow timestamp column declared as an event-time column must be
timezone-naive (interpreted as UTC) or carry the explicit timezone `"UTC"`;
any other timezone is rejected with the column path in the error.

## `Epoch`

`Epoch` is a newtype over `u64` identifying one checkpoint within a job
lineage. Value `0` is reserved as the "no checkpoint" sentinel and is
unconstructable: `Epoch::new` returns `None` for it, and it is never
injected. `Epoch::INITIAL` is `1`, the first checkpoint of a fresh
lineage, and `Epoch::next` increments by exactly one with a checked overflow. Epochs are strictly increasing within a job lineage. Serialization
stores the exact value. A fresh private checkpoint lineage begins at
`Epoch::INITIAL`; recovery selects the latest valid manifest and allocates its
epoch's checked successor. Exhausting `u64` fails rather than wrapping.

## Job and operator context

`StreamJobContext` is the immutable, job-scoped context shared by every task
of one streaming job. It carries the job ID, the plan fingerprint, run
settings as a `JsonMap`, an optional deadline, and the cancellation token.
The constructor requires a UTC deadline. `check_cancelled` fails with
`CalcFlowError::Cancelled` when cancellation was requested or the deadline
has passed.

The internal runtime derives immutable source, node, and sink task scopes
from this context. A scope carries its task kind and validated identity while
sharing the same job context; creating a blank, whitespace-only identity or
one containing NUL fails before task registration.

`StreamOperatorContext` is the execution context an operator task hands to
one stream operator. It borrows the job context and exposes:

- `job()` — the owning job's immutable context;
- `operator_id()` — the operator's node identity;
- `input_watermark()` — the current input watermark `WM_in`, or `None`
  while undefined;
- `check_cancelled()` — the job liveness check;
- `record_late_rows(dropped, max_lateness)` — cumulative late-data counters:
  dropped row-window assignments, the count of batches that contained at
  least one dropped assignment, and the maximum observed lateness. Row
  payloads are never accepted, and only window operators call this. Counter
  overflow fails transactionally instead of wrapping. Runtime-created
  contexts share one task-owned recorder, so late and null-event-time totals
  persist across handler calls and appear in crate-private status/metrics.

The crate-private task constructor also supplies the minimum effective output
edge budget. A window close uses that budget to split deterministic output
rows before enqueue; the public constructor
uses the default budget plus an isolated recorder.

## The operator emission boundary

`StreamOperator` is the continuously running operator trait: it receives one
named-ingress batch per call and emits only through a `StreamCollector`. The
port, schema, and UDF metadata accessors live on the shared `OperatorMetadata`
supertrait so the batch and stream compilers validate them once. The
handlers are:

- `process_data(ingress, batch, context, output)` — processes one batch
  from the named ingress. A failed handler never forwards a partial control
  event.
- `on_watermark(watermark, context, output)` — reacts to an input-watermark
  advance; a window operator emits newly closed windows before the runtime
  forwards the watermark.
- `on_end(context, output)` — flushes once after every ingress has ended.

Handlers never see barriers, and watermarks arrive as typed `EventTime`
values.

The managed state lifecycle awaits `prepare_checkpoint_async(context)` after
barrier alignment and before synchronous `checkpoint(epoch)` capture. Built-in
operators prepare state asynchronously, yielding during index writing and moving
bulk hashing or compaction to blocking workers. Managed capture shares prepared
immutable segments and bounded metadata. Direct callers
of `checkpoint` must first await preparation if they need this property; Join
and ASOF retain synchronous encoding fallbacks for direct calls. Durable v4
persistence is runtime-owned and proceeds asynchronously after capture.
`restore(snapshot)` applies a captured snapshot, and
`reset()` returns the operator to its freshly constructed state. The
defaults are stateless: capture returns an empty snapshot, restore rejects a
non-empty one, and reset succeeds.

`OperatorStateSnapshot` carries small bounded JSON `inline_metadata` plus
named `segments` of allocation-shared `StateSegment` values (immutable bytes
with a SHA-256 computed at construction). Keyed row state never appears
inline, and no segment may carry secrets; the runtime assigns object paths,
lengths, and checksums during v4 persistence.

Streaming Join writes native layout 12 for inner joins, 13 for left semi
joins, and 14 for left anti joins. Its metadata binds the Join spec, row-ID
and output-sequence frontiers, metrics, ended state and epoch. Native
pages contain immutable run payload and identity columns, key bucket and
expiration indexes, shared keys and control counters. The managed runner passes
`NativeCapture` directly to manifest-v4 persistence; direct
`checkpoint()`/`restore()` uses the same page encoding as an
`OperatorStateSnapshot`. Restore requires the native layout for the join type.

Output projection is applied while materializing a result and does not create a
second retained-schema checkpoint layout. Restore validates the spec, page
inventory, Arrow schemas, group IDs, row locators, ordering, coverage, frontiers
and retained accounting before installing the run core and shared key store.

Join validates ingress and input schema before reserving batch-admission
metadata. Inputs with at most 64 physical rows and four record batches use
inline metadata storage; larger inputs require a checked workspace reservation
before row classification. Under an explicitly finite runtime memory pool,
refusal reports a workspace error before row-level semantic errors, output or
new retained-state commit. This is separate from state and match limits and
does not increment their failure counters. The default runtime has no implicit
memory-pool limit.

Admission preserves null/late classification and routes retained rows through
the shared key store. Per-side logical charges cover live run payloads,
identity and locator columns, run owners, per-key bucket capacity and
expiration-index capacity. Output projection does not change those retained
charges. Prospective admission includes replacement overlap, and restore checks
the reconstructed live totals against metadata before applying the configured
limits. Physical payload and temporary work reservations separately fund actual
storage.

Join tracks run-ID, row-ID and output-sequence frontiers independently of
watermark progress. Native capture caches clean run identity, key bucket,
expiration and shared-key page images. A side starts packing its bucket index
into one page when it has 8 to 128 buckets and at most 16,384 stored bucket
entries, including consumed prefixes. The page keeps its slot when the bucket
count falls below eight, including when the side becomes empty. An inner Join
includes up to 65,536 stored expiration entries in the same packed page.
Once a packed side exceeds an applicable upper bound, it uses per-key pages
until the state is reset or restored. Other layouts track expiration changes
in a separate page.
Restore reads v4 per-key snapshots and both packed layouts. A combined
bucket and expiration page requires Join control version 3.
Retired runs and buckets drop cached pages, and unchanged key records are
shared. Control pages are reused when their counters are unchanged.
Capture assembles only upsert/remove changes against the previous page lineage
and incrementally maintains page-count and reservation summaries. Persistence
applies those changes directly to the previous partition index and writes only
changed payloads plus metadata; clean handles remain unchanged. Direct
snapshots materialize every page, and each epoch serializes a complete
partition index.

A refused, cancelled or invalid native restore leaves the installed state
unchanged. See [checkpoint coordination](#checkpoint-coordination) for the
separate runtime capability envelope.

On the built-in window's per-window path, the operator only marks touched,
created, and closed window keys while processing data and control events, then
encodes the net operations as one immutable Arrow IPC delta on a blocking worker
during asynchronous checkpoint preparation. A window that opens and closes
between two checkpoints cancels out of the delta entirely; a closed window that
earlier checkpoints persisted owes the next checkpoint one tombstone. Its
synchronous checkpoint encodes the same pending operations as a compatibility
fallback for direct callers, then assigns deterministic segment IDs, moves
prepared buffers, and captures bounded metadata. Restore validates every
metadata field, Arrow schema, group-key encoding, row order, and accumulator
shape on a worker before replacing live state. More than 32 retained deltas
prepares one replacement base at the next capture; old immutable segments remain
live until manifest reachability collection can remove them.

`StreamCollector` is the only way a stream operator emits. `emit(port,
batch)` validates the port name, the `BatchKind`, and the optional exact
Arrow schema against the compiled output ports, then enqueues the batch; a
validation failure returns `CalcFlowError::Compile` before the batch reaches
an edge, so an invalid batch never produces a downstream side effect. Control messages can never be emitted through this trait:
watermark, barrier, idle, and end-of-input forwarding is runtime-owned.

`EdgeCollector` is a public in-memory `StreamCollector` helper for tests,
benchmarks, and callers that invoke an operator directly. It validates against
the supplied output ports and stores data messages in per-port FIFO outboxes;
`drain(port)` empties one outbox, while an unknown port drains to empty. It is
not the collector used by the private continuous operator-task runtime.

The crate-private operator task instead constructs a
`ChannelStreamCollector` for each handler call. It performs the same
port/kind/schema validation, validates every destination, and then sends the
message directly through the output's bounded `EdgeSender` fan-out. Validation
therefore fails before any edge observes the batch, and every edge applies its
own capacity and accounting.

Runtime edges use `edge_channel`, a bounded FIFO with atomic envelope, row, and
estimated-byte accounting. For `EdgeBudget { max_rows: R, max_bytes: B }`, the
queue admits at most `R` envelopes, independently at most `R` charged rows,
and at most `B` charged bytes. Every data or control envelope consumes one
slot, including a zero-row/zero-byte data batch. Direct callers choose
`R >= max(required_row_limit, required_simultaneous_messages)`. Zero-row data and control traffic are bounded by the envelope limit.

Reservation is atomic with enqueue and is released exactly once on receive or
queue teardown. Each queued message stores only its row and byte charges.
Closing the receiver permits draining. Dropping it frees the queue storage
even if the sender is still alive. A blocked send owns no reservation.
An oversized data message
fails before enqueue, a closed receiver wakes blocked senders, and each fan-out
edge is charged independently even though immutable payload buffers are
shared. The default `Block` path therefore propagates a slow consumer through
sink, operator, source task, prefetch slot, and source pump. FIFO order, close wakeup, and single-producer ownership apply to every edge.
Row and byte budgets must be positive and fit the native address space;
there is no smaller global row or byte ceiling. The default row budget is
1,000,000; callers may explicitly configure larger batches and queues.
Project-v3 stream runtime options use the same bounds. Row and envelope backpressure remains active when the byte budget is
`usize::MAX`; these queue charges do not cap total runtime or process memory.
Caller-driven sessions apply the same oversize rule but no queue capacity; see
[caller-driven sessions](#caller-driven-sessions).

Project-v3 JSON requires an `options` object and preserves its historical field
defaults: `{}` or omitted budget fields use 10,000 rows and 64 MiB. The omitted
checkpoint interval remains 30 seconds. This keeps existing documents and
their durable fingerprints stable. New `StreamRunOptions::default()` values
serialize the current one-million-row default and address-space byte budget explicitly;
explicit project values are preserved and participate in the project fingerprint.

## Stream plan compilation

`PipelineBuilder::compile_stream` validates and consumes a graph into an
immutable `StreamExecutionPlan`. Every stream-rule violation is reported at
compile time, before any source opens:

- multi-input (multi-alias) SQL nodes are rejected;
- nodes offering only a batch operator are rejected;
- delivery requirements naming an unknown graph output are rejected;
- volatile DataFusion scalar UDFs are rejected when any output requests
  exactly-once delivery;
- read-only expression and SQL queries that call a volatile built-in
  function or a wall-clock built-in function (`now`, `current_date`, or
  `current_time`) are rejected. Every call is resolved against the
  built-in default function registry and matched by its canonical name
  after parsing, so the `current_timestamp` and `today` aliases and the
  no-parenthesis keyword spellings are covered too, with the same error
  shape as the volatile rejection. Wall-clock reads would otherwise make
  a checkpoint replay of the same input produce different output.

Stream graphs compose unary expression nodes, single-input SQL nodes,
explicit stream providers, `RollingOperator`, `CrossSectionOperator`,
`UnionOperator`, `WindowAggregateOperator`, and the two-input bounded
event-time `StreamJoinOperator` and `StreamAsofJoinOperator`. A union's two or
more input ports share one
kind, one required flag, and one exact schema, or are all schema-less.

The compiled plan records the deterministic topology, stable edge IDs, the
source and sink binding slots (external input and output names in
deterministic order), the semantic fingerprint, and the per-output delivery
requirements. For stream plans, the semantic fingerprint also freezes every
operator's checkpoint capability and state-layout version. It never executes
directly. The public source-driven `StreamingRunner` consumes it into owned
runtime nodes, internal edges, and
synthesized bounded source and sink boundary edges. Pure array graphs need no
table engine:
`requires_datafusion` reports whether any node needs a DataFusion session.

`StreamRequirements` records the requested `DeliveryGuarantee` per graph
output — `BestEffort`, `AtLeastOnce`, or `ExactlyOnce`; outputs absent from the
map default to `AtLeastOnce`. The guarantee is scoped to one output, not a global property
of the plan. Compilation applies the deterministic-UDF rule above. Before a
checkpointed job starts, whole-job preflight proves every reachable
source, operator, bounded edge, and bound sink for each exactly-once output.
It reports the output and first incompatible stable component before connector
lifecycle work. A job with `StreamRuntimeConfig.checkpointing=false` rejects
every exactly-once request and every sink requiring an epoch commit protocol.
It also rejects immutable source history before connector lifecycle work.
The frozen requested/effective proof is kept for every output. A best-effort request is never upgraded; an at-least-once request is
downgraded explicitly when a reachable source is lossy or unreplayable; and no
request is silently upgraded. Every runnable checkpoint-disabled output has
effective `BestEffort` delivery, even when its sources are replayable.

Two hashes describe the plan:

- the semantic fingerprint covers execution mode, graph structure, operator
  configurations, and the UDF catalog; it decides checkpoint compatibility;
- the runtime-config hash covers `StreamRuntimeConfig` — checkpoint mode, interval
  and timeout, the per-edge envelope/row/byte budget, and retained epochs —
  and feeds observability and diagnostics only, so retuning it never invalidates
  checkpoints. Durations must be exact multiples of one microsecond, and
  both budget fields must be positive. The Rust default enables checkpointing;
  the Python `checkpointing=None` default resolves per entry point, off for
  convenience streams and on for `StreamingRunner`. Other defaults
  are a 60-second checkpoint
  interval, a 600-second checkpoint timeout, 1,000,000 envelopes and rows per
  edge, no byte ceiling below the native address-space limit, and two retained
  epochs. Set an explicit edge byte budget when needed.

## Job preflight

The crate-root `StreamingRunner` runs a bounded
source-to-operator-to-sink job with optional managed epoch checkpoints and
returns an owning `StreamingJob`. Its public connector and lifecycle types project the
internal task/coordinator machinery without exposing control-message
constructors or connector payloads.

`StreamingRunner::new` requires managed storage and defaults to checkpointing.
`StreamingRunner::without_checkpoints` owns no storage and sets
`checkpointing=false`; a supplied runtime config must agree with that choice.
The immutable job context exposes the selected mode to operators. Disabled
jobs retain live state and all runtime budgets, but omit recovery-only Join,
ASOF, SQL, and Window bookkeeping, checkpoint coordination, restore, and
terminal snapshots. EOF still drains final output and awaits cleanup. The
checkpoint status retains its existing empty projection; configuration, rather
than a zero epoch count, identifies disabled mode.

One pure whole-job preflight consumes the plan and validates the context
fingerprint, runtime topology, every source and sink route, duplicate or
missing bindings, source capabilities and first-hop budgets, and sink delivery
mechanisms. Each external-input binding name is the source's stable runtime and
durable identity. Its declared Arrow schema, native-watermark behavior, replay
positioning, delivery losslessness, and batch bounds are sampled once and
frozen before lifecycle work; that descriptor participates in the durable
identity check on recovery. For every requested exactly-once output, preflight
walks the reachable subgraph and requires a lossless, exactly replayable source,
deterministic operator checkpoint/restore, bounded lossless edges, and only
transactional or unbounded epoch-idempotent sinks. A lossy source, ordinary
sink, or bounded idempotency horizon fails the named output before a connector
opens, an operator resets or restores, a state lineage is opened, or a task is
registered. Independently of an output request, a checkpoint-enabled job
admits only operators explicitly classified as stateless or versioned
checkpointed-stateful; an unproven third-party stream operator fails before
task registration. The compiled graph node ID is the stable operator ID and
must be unique and portable.

Status exposes both requested and effective delivery for each output. Lossy or
unreplayable routes project `BestEffort`, even when the project used the
default at-least-once request, so observability never overstates the runtime
contract.

Public diagnostic projection also treats source identity as untrusted. If a
validation path contains a non-portable source ID, projection fails closed to
the generic validation error `source ID is not a portable identifier`, with
`Source` as the component kind and no `component_id`. The original ID,
underlying message, and source chain never enter `Display`, `Debug`, or serde
output, so an invalid identifier cannot smuggle a secret into diagnostics.

## Source tasks and accepted positions

A source binding owns two supervised tasks:

- the pump is the only caller of `StreamSource::open` and `next`, keeps at
  most one poll in flight, and feeds a one-item prefetch slot;
- the source task drains that slot, remains responsive to cancellation, and
  submits each event through the job-scoped progress owner;
- teardown drops a blocked `open` or `next` future, never polls that source
  again, and calls `close` before the pump finishes.

The source boundary executes one ordered lifecycle: restore the
durable cursor/end state, open and read, participate in each checkpoint
barrier, observe end once, then close during teardown. A source restored as
ended skips open, read, and later barriers, so restart cannot repeat its end
effect.

For each data event, the binding ID replaces connector-supplied source
identity, the runtime assigns a checked per-binding sequence, and existing
JSON attributes are preserved immutably. Cursor order keys must strictly
advance, including past a recovery cursor, or the batch is rejected before
enqueue. A cursor tagged for another stable binding is likewise rejected
before its batch reaches an edge. Source-provided watermarks must not regress. `None` becomes one
ordered `EndOfInput`; source-provided `Idle` and watermark events share the
same per-edge FIFO as data. Progress keeps the latest observed cursor separate
from the durable recovery cursor.

For a periodic checkpoint, every live replayable source pauses new admission
and settles its accepted slot. The `LiveProgressCoordinator` then holds its
serial drive boundary, drains ready pre-cut inputs and timers, requires zero
pending receipts, and fans out `Barrier(E)` over the source routes it owns.
Only a successful fan-out resumes source polling; it does not acknowledge the
cut as durable. The observed cursor becomes durable only after manifest
publication and sink settlement. Idle sources participate. Ended and previously restored-ended
sources contribute their final cut out of band and never reopen or receive a
post-end barrier.

`TaskSupervisor` assigns stable IDs in registration order and start-gates
tasks until registration is complete. The first observed task failure starts
cancellation convergence, every sibling is joined, simultaneous primary
failures are reported in stable task-ID order, and panics become
`CalcFlowError::TaskPanicked` with the stable task identity. Source failures
signal cancellation before potentially blocking teardown work, so siblings
can converge promptly.

Failed operators retain their ingress and output endpoints until the original
result is recorded and job cancellation is signalled. Edge closures caused by
that failure therefore cannot displace the originating operator error,
including failures during checkpoint alignment and state staging. Independent
simultaneous failures still retain their stable task-ID ordering.

## Operator tasks and barrier alignment

For an admitted single-source chain of Rolling, CrossSection, Expression, or
native array sequence nodes without checkpoints or restore, the source task drives an
inline pipeline over session edges after each input event. Logical task
reservations identify morsel workers and failure origins, and sink emission provides
backpressure through a bounded edge. Pipeline completion releases the reservations.

A managed checkpoint job can use one operator driver for two to eight prepared
computed Expression nodes with exact connecting schemas. This path requires one
Tokio worker, one source advertising at most 64 rows per batch, a Generated
watermark policy with a zero emission interval, and one ordinary sink. The driver
passes batches directly between logical operators and sends progress and barriers
in the same order. The source and sink use bounded physical edges. Each logical
operator retains its task identity, metrics, and place in checkpoint alignment
and v4 recovery.

One logical operator task owns each compiled stream operator. It selects ready
ingresses without weakening per-ingress FIFO, validates data emissions before
the first send, fans out over real bounded edges, and owns one lazy
operator-scoped DataFusion runtime when table work requires it. Aggregate
watermarks call `on_watermark` before runtime forwarding; aggregate idle and
all-ingress end are runtime-owned. Multi-ingress watermark and idle handling
uses the progress driver's minimum and idle-epoch semantics. `on_end` runs
exactly once after every ingress observes explicit end-of-input. A closed
channel without an earlier explicit end is a failure, not synthetic EOF.

Join and ASOF also own one preparation task per live ingress on the existing
Tokio runtime. Each task stages at most one envelope. Join groups sixteen
64-row classification masks into each internal message. One pack can be queued,
one prepared by the producer, and one drained locally by the operator; only
loading a new pack acquires the receiver lock. Packs end at physical record
boundaries, and scratch stays fixed rather than growing with the input batch.
This transport granularity does not limit input batch size or CPU concurrency.
ASOF sends one null/late summary and, for compatible typed keys, a batch-local
order proof. Envelope readiness is published before preparation completes.
The operator still selects
ready inputs and alone validates current progress, resolves and publishes key
identities, applies limits, emits, commits state, and aligns checkpoint cuts.
ASOF rejects stale watermark facts and rechecks the boundary against resident
identities; generic key ordering retains its existing canonical-byte path.
Controls remain FIFO and require owner acknowledgement before preparation
reads another envelope. All waits are cancellable; task exit, failure and panic
join every preparation task before releasing the operator.
On operator failure or panic, the failure trigger is recorded and job cancellation
is signalled before joining preparation tasks. Each task returns its physical
receiver, including on cancellation or a contained panic, to the retained operator
frame. The supervisor publishes the original result and converges before that
frame releases the receivers, so resulting edge errors remain secondary.

For an inner Join with flat, non-nullable output, the run path can plan all
output ranges before the first send and gather one range at a time. It uses
this path when the matches exceed the smaller of the edge row limit and
64,000 rows. Each range must fit the byte limit and any Arrow offset bounds.
An uncertain charge, a computed product or terminal packing keeps eager
materialization. The Join commits input state and output sequence numbers
only after every send succeeds. The queue and downstream consumers can still
retain previously delivered batches.

In a checkpoint-enabled job, an operator removes only barrier-arrived
ingresses from receive selection; their post-barrier traffic remains in the
bounded edge or its bounded ingress preparation stage while other live ingresses
continue. Ended ingresses count as an out-of-band cut. When every required ingress reaches epoch E, the task awaits
checkpoint preparation, captures an immutable operator snapshot, obtains its
v4 capture reservation, acknowledges the coordinator, then forwards the
barrier and reopens its live ingresses. Object persistence and manifest
publication continue asynchronously. An identical repeated barrier is
idempotent. A foreign, conflicting, future, or regressed epoch fails closed.
Capture or reservation failure before forwarding sends no acknowledgement or
downstream barrier. A later persistence failure invalidates the active epoch
and live job; the last durable manifest remains the recovery truth.
Stateful snapshots carry the operator's nonzero state-layout version in their
inline metadata. Recovery removes that envelope only after checking the stored
version against the compiled capability; missing or mismatched versions fail
closed before operator tasks are spawned. Stateless operators must produce and
restore empty state.

ASOF additionally receives every ingress progress change through a private
compiled-operator hook with a bounded collector, including changes that create
no new aggregate watermark emission. It finalizes left rows only after both
sides strictly pass their time or end. Idle ingresses keep their watermark in
that decision, and output idle is suppressed before dual EOF. After emitting
all rows below the unfinished-input minimum `C`, ASOF forwards at most `C - 1`
microsecond; no watermark is emitted for an underflowing predecessor. This
preserves downstream acceptance of later legal rows at `C`. The public
`StreamOperator` trait gains no new control-injection or callback requirement.

ASOF admission preflights shared keys, immutable run payload/identity columns,
locator indexes, and workspace before committing a complete batch. Fresh
right runs derive positions from row offsets while filling the per-key
indexes. A new right bucket with at least four rows shares one immutable
array of positions between its payload and identity indexes. Their live
prefixes advance independently. Appends merge once while the live slices
coincide and separately after they diverge. Both logical capacities remain
charged. Unordered inputs can still need a temporary sort for duplicate
detection. The admission budget retains its conservative workspace allowance.
Restored runs use their separate live payload and identity positions.
Per-key locators preserve `(time, sequence)` order, while pending left
locators use canonical `(time, key, sequence)` order. Finalization selects a
closed prefix, materializes left/right locators through Arrow `take` or
`interleave`, and commits that prefix only after output acceptance.
Right eviction cuts expired or dominated payload prefixes and separately
retires identity-only history when right progress or EOF permits.
The semantic state version is `3`. Layout/accounting version `12` uses
`arrow-columnar-60.2.0` and stores canonical shared keys, per-run
identity/payload columns, and control/index-capacity descriptors.
Eligible source-history routes instead retain versioned callback
replay records whose segments use native v4 source-history handles.
Restore cross-validates native rows/counters/terminal state
with the wrapper's ingress progress and output frontier before readiness is
acknowledged. All sources reaching ASOF must have a non-disabled valid watermark
policy at preflight. See [ASOF state and recovery](asof-join-guide.md#recovery-status-and-delivery).

## Sink tasks

One sink task owns each graph output and writes each batch to its configured
sinks in stable order. The third sink does not see a batch when the second sink
fails. Natural completion and graceful shutdown drain the accepted prefix;
explicit cancellation makes no drain promise. A checkpointed at-least-once
output may use ordinary sinks: the manifest records `Ordinary` with no
pre-commit metadata, and restart does not call a transactional recovery hook.
On a nonterminal barrier, an output composed entirely of ordinary sinks can
continue draining its bounded edge once it acknowledges the cut. The
coordinator records its completion after manifest durability. Writes after
the cut may replay from the prior manifest after a failure. Transactional and
unbounded epoch-idempotent sinks instead begin the epoch, pre-commit bounded
canonical metadata after the barrier, and commit only after the manifest is
durable.

## Checkpoint coordination

The checkpoint coordinator owns one bounded FIFO and at most one active epoch.
Its checked phases are `Requested`, `SourcesCut`, `OperatorsSnapshotted`,
`SinksPrecommitted`, `ManifestDurable`, `SinksCommitted`, and `Completed`.
Participant sets come from preflight; byte-identical duplicate acknowledgements
are idempotent, while missing, foreign, out-of-epoch, or conflicting evidence
fails the job. Periodic, manual, and terminal requests share the FIFO and the
same checked epoch allocator; accepted manual requests are neither coalesced
nor removed when their waiter is dropped. Manual completion is reported only
after the manifest is durable and every sink commit is acknowledged. Timeout
never skips an epoch. Cancellation before manifest durability fails the active
and queued requests, while cancellation after durability finishes the sink
commit attempt or leaves the job in `RecoveryRequired`.

## Manifest publication and recovery

The runner's sole durable recovery truth is its canonical manifest v4 with
`job_kind="runner"`. V4 storage persists source cuts, native source-history
handles, native or opaque operator state with ingress and output-frontier progress,
and sink recovery blocks. Final manifest publication runs on a blocking worker.
Recovery selects the highest complete epoch and validates semantic identity,
exact participant sets, handles, lengths, and checksums. Legacy v3 manifests and
source history are rejected rather than converted; corrupt higher candidates
fail closed. A `runtime_config_hash` mismatch remains a non-blocking private
diagnostic.

Managed Rolling can persist native StateTable pages for two Float64 row-window
means over the same input column with the error late policy. The node's
partition index identifies the state pages, operator progress metadata, and
pending rows at the cut. An unchanged finalized StateTable page keeps its
immutable handle across epochs. Rolling can share one packed object among the
changed counter and ring pages in a cut. Each cut writes its changed state,
pending Arrow objects, and partition index before publishing the manifest.
Retention follows all page handles to the epochs that wrote
them. Rolling's pending rows retain their original watermark finality after
recovery. The managed Runner selects the page reader from the Table manifest
entry and the prepared Rolling node.

A compatible opaque Rolling checkpoint remains readable. The first native cut
after that restore publishes a complete page inventory, which becomes the base
for later cuts. The current reader supports individual and packed Rolling
pages. Restart from a cut containing packed pages requires a binary with pack
support.

`SourceHistoryContext` archives each regular file directly as an immutable v4
object and returns a public `SourceHistorySegmentHandle`.
`SourceHistoryManifestEntry` carries these handles in canonical order without
v3 operator-state staging or conversion. The handle's raw `byte_len` drives
storage and prepaid buffer budgets during archive, restore, and load; reads
verify the persisted checksum. Restore validates the history contract, owners,
canonical order, and unique identities before use.

Later manifests carry unchanged history handles, including handles created by
earlier epochs. Retention preserves every object referenced by a retained
manifest and removes unreferenced objects and temporary manifests. Restored
ended sources contribute their history to out-of-band final cuts without
reopening. ASOF ordinary and terminal v4 recovery retain `source_replay`
metadata and configure replay through these restored native histories.

The separate public `StateLineageBackend` API retains the low-level staging
contracts below; native v4 source history does not pass through them.

`StateLineageBackend::stage_segments` accepts borrowed handle/byte-slice pairs
as `&[(&StateHandle, &[u8])]`. Its provided implementation preflights conflicting
identities at the same path, processes exact duplicate pairs once, and delegates
to `stage_segment` sequentially in first-appearance order. A duplicate handle
with different bytes is rejected. Existing backend implementations retain
their single-operation guarantees without implementing another method. Local
also rejects distinct handles that resolve to the same staging target. Empty
input succeeds without staging I/O.

The local backend holds publication serialization for the complete staging
batch. Each new file is written, flushed, synced, and persisted without
overwriting an existing file. After all requested files pass integrity checks,
each affected staging owner directory is synced once. Single `stage_segment`
calls retain a complete staging durability boundary before returning success.
Visible staged bytes from a failed attempt must be verified and their directory
synced again on retry; matching bytes alone do not establish durability.
Directory creation retains separate ancestor synchronization, including retries
through a fresh lineage session. Subsequent publication renames segments in
order and syncs each affected committed directory once; manifest publication
retains its separate durability boundary.
Staging retries, local staging validation and the final check before a
rename read segments in 8 KiB chunks. Already committed publication retries
and explicit loads still read the complete segment.

`StateLineageBackend::publish_segments` provides a compatible sequential default
for other backends: it preflights conflicting handles and exact duplicates,
accepts successfully verified committed handles, and calls `publish_segment`
only for missing handles. Its success retains that backend's existing
committed-read and publication guarantees. Retrying visible committed files
with the local backend verifies their bytes and repeats directory confirmation
before reporting success.

A failed staging or publication batch can leave complete, visible orphan files;
it does not advance the session's carried or verified handles or working pins.
Classification or staging failure starts no publication and produces no
manifest or checkpoint acknowledgement. Managed cancellation starts no batch
when already requested; once admitted, the entire batch, including its backend
lock wait and remaining segments, settles while lineage ownership is retained.
Cancellation during staging then returns without validation, publication, or
new session entries, pins, or acknowledgement. Arbitrarily dropping a public
backend future does not provide this managed settlement guarantee.

The managed filesystem durability guarantee applies on Unix platforms. On
non-Unix platforms, including Windows, file contents are synced but parent
directory changes are not synced; an operating-system crash or power loss can
lose a recently published segment or manifest. Process restart recovery still
validates the files that remain, but do not rely on the managed local backend
for durable exactly-once recovery across a Windows crash.

Every transactional sink pre-commits before manifest publication. When the
coordinator can establish that publication did not occur, it sends an explicit
abort command to prepared sinks. If that command cannot be delivered, the sink
preserves its transaction and reports that recovery must resolve the manifest
status; a closed or timed-out command channel alone does not prove that abort
is safe. After rename, an installed manifest remains recovery intent even when
parent-directory sync or the publication acknowledgement is ambiguous:
prepared sinks are preserved. A durable manifest authorizes idempotent external
commit, and a partial multi-sink commit completes forward during recovery. No
second durable completion record competes with the manifest. Retention failure
after commit fails the live job but does not invalidate the completed epoch.
Once publication is durable, the runtime sends sink commit commands before
acknowledging source cursors. Settlement records the ordered phases Published,
SinksCommanded, CoordinatorDurable, SinksFinalized, and SourceAcked. Source
acknowledgement has the configured checkpoint timeout. A failure or timeout can leave an
already committed sink; the durable manifest remains the recovery intent.
The live job reports recovery required rather than aborting that transaction.

Sink checkpoint lifecycle calls and checkpoint-channel waits have the configured
checkpoint timeout; connector open has a private 30-second bound and a separate
35-second bound for any native open settlement. Recovery has a private
ten-minute bound, and close has a five-second bound. Cancellation interrupts
pending pre-commit. A prepared output with a transactional or epoch-idempotent
sink waits for the coordinator's Abort, Preserve, or ManifestDurable decision
despite cancellation. Terminal settlement uses this command exchange for all
outputs. An absent command requires recovery before restart. Kafka's synchronous
transaction calls run through a per-producer asynchronous FIFO queue; only
active calls use blocking workers, leaving Tokio executor threads free. Queued
calls remain ordered after the outer wait expires: a later pre-publication
abort cannot overtake a late begin or flush. Kafka transaction initialization
runs on a bounded native thread. If connector open is cancelled or times out,
the runner retains the sink and lineage until initialization settles or the
private settlement bound expires. A connector that does not settle within that
bound fails its launch.
If the Kafka native call exceeds its own timeout and finishes after the
settlement bound, a late transaction fence remains possible; operators must
resolve that failed launch before reusing its transactional identity. Durable
recovery reconciles uncertain post-publication commits.

Checkpointed startup remains gated. Pure preflight completes before the runtime
opens the lineage, strictly selects and validates the manifest, reloads
operator state, creates fresh durable progress, resets/restores operators,
opens non-ended sources with their exact cursor, opens sinks, and completes
transactional recovery before the data gate is released. Ended sources are
removed before connector ownership.

On Unix, managed storage opens the root under a lease and syncs the root and
its ancestors after creating the state and manifest directories. Each v4
checkpoint also syncs the distinct parents of its object and manifest paths.
Up to eight workers can sync the existing directory entries concurrently.
Each group must finish successfully before the corresponding files can be
installed. Retries repeat these checks even when the directories exist.

During managed storage initialization, the state and manifest directories
each receive a separate write, sync and removal probe. The probes can run
concurrently on blocking workers. Each worker holds the managed root lease
through cleanup, and opening waits for both results. The local backend
validates or creates its `locks`, `staging` and `committed` directories
before synchronizing their shared parent once on Unix. It also synchronizes
on reopen because an earlier attempt may have created the directories and
then failed to sync them. Segment and manifest publication still perform
their own durability checks.

The durable projection contains source cursor/sequence/end/watermark policy and
native history handles, operator ingress progress, output frontiers and state
handles, and sink recovery metadata and blocks. It never serializes execution trace history,
pending receipts, or process-local timer coordinates. Restored timers re-arm
from a fresh origin with their complete configured delay. A zero-interval
generated binding has no watermark timer, so restore arms no watermark
deadline for it; its idle timeout, if any, still re-arms.

## Terminal recovery

After the data-plane end cut, the coordinator allocates a terminal epoch out
of band. Operators capture post-`on_end` state and sinks pre-commit final output
without any post-end barrier. A terminal manifest is recognized only when all
source and operator ingress entries are ended. Recovery from it opens only
sinks after restoring each Join and ASOF operator and validating native terminal
state, ingress progress, and output frontier. Restored ended-ingress observations publish before operator
entry. Recovery completes any sink commit, closes resources, and returns
natural completion without starting data-plane handlers, reopening sources,
or repeating `on_end`/final-window emission.

## Cancellation and ownership

The public `StreamingRunner` and `StreamingJob` own three-stage launch, status,
terminal arbitration, cancellation, graceful drain, and joining over an
internal runner-scoped reaper. Operator entry completes before connector open;
all connector opens complete before the data gate is released. A dropped start
observer cancels the provisional launch. A dropped job transfers convergence
ownership to the reaper, and a later start or runner shutdown joins it. Task
failure wins over explicit cancel, which wins over deadline expiry; concurrent
and repeated observers receive one immutable outcome.

If a claimed job's driver is aborted, its owned work is joined before an
outcome is published to existing waiters. Preserve an already prepared outcome
or committed terminal decision, including a primary task failure. Otherwise
the driver failure uses the existing public
`Failure` cause and runner-lifecycle error origin, without inventing a logical
task identity. A start-only failure cannot replace an outcome after the job
has been delivered.

Private source, operator, and sink tasks, the task supervisor, and runner
connector-open/close paths create operational
`CalcFlowError::TaskPanicked` values with a stable task ID. Together these
boundaries cover connector `open`, `next`, `write`, and `close` panics plus
operator and uncaught task panics. Captured panic text is valid UTF-8 and at
most 1,024 bytes; non-string payloads become `non-string panic payload`. A
caller-driven session has no tasks and returns contained operator panics as
`CalcFlowError::Operator` instead.

Source, operator, sink, progress, checkpoint, filesystem, and connector work
remain owner-settled under cancellation: the owner waits for in-flight state
and manifest operations before reporting terminal completion. A failed or
cancelled launch closes every resource whose open began in stable order. Each
close has its own private five-second bound, and a close error, panic, or
timeout becomes a typed bounded secondary diagnostic without replacing the
primary failure. Cleanup continues through later resources and converges task,
queue, state-lease, transaction, provisional-launch, and reaper ownership.

## Caller-driven sessions

`StreamSession` is a second public execution path for a compiled
`StreamExecutionPlan`. It drives an admitted plan from the caller's thread
instead of from source, operator, and sink tasks. Python binds this path for
tables through `TableExpr.session` and `Program.session`, and for ordered native
arrays through `ArrayExpr.session`. The rules below
differ from the runner path; everything else follows the per-operator code
described above.

**Admission.** Construction admits one dynamic source binding and plans with
Rolling, CrossSection, Expression, Union, and native array-sequence nodes.
This includes rolling RSI, ATR and MACD, plus late side outputs from rolling
and cross-section stages. Static inputs and
ExactlyOnce outputs are outside the admitted set. Python table sessions accept
and emit Arrow tables. A [native array session](../array-engine/python-api.md#native-array-sessions)
accepts one floating vector per push and returns an aligned Float64 vector.
Before compiling the plan, Python raises `ValueError` for an unsupported
sequence declaration. For example, `source.session(runtime=runtime)` raises
this error when `source` is a bare `array_input`. Rust plan admission reports
unsupported graphs as `InvalidArgument` at the `session.*` field paths listed
in the [Rust reference](rust-api.md#caller-driven-stream-sessions).

**Scheduling.** A call first validates its input: input ID, batch kind and
exact schema, input envelope budget, watermark, `Ordered` event time, and the
next source sequence. It then stamps the batch as a source task does, with the
binding ID, a sequence starting at 0, the original attributes, and no cursor.
It enqueues `Data` on the source route followed by a `Watermark` when the
effective watermark advances; `advance` enqueues only the watermark and
`finish` enqueues `EndOfInput`. Nodes run in the plan's topological order.
Each node empties its ingress queues in FIFO order through the runner's
message dispatch and runs end-of-input finalization once after every ingress
has ended. Watermark aggregation, late-port suppression,
output frontiers, and `on_end` therefore follow the runner's per-operator code.
Running each node to quiescence in topological order is one legal runner
schedule; a union drains its first ingress before its second. Watermark, idle,
and end-of-input messages that reach a graph output are not returned. The
session constructs these control messages itself from validated call
arguments; callers still cannot construct control messages.

**Threads.** All operators run on the caller's thread. A session with an
asynchronous adapter retains a current-thread Tokio runtime with only the
timer driver. A fully synchronous session releases the setup runtime before
returning from construction. Rust data calls reject an existing Tokio runtime
context before doing any work.

**Edges and budgets.** Session edges are FIFO queues that apply the oversize
rule of runtime edges to every envelope against the configured `edge_budget`
and report that budget, so operators chunk output exactly as on runner edges.
They have no queue-capacity backpressure: a queue holds everything its producer
emits during that producer's turn, and the call returns only after every queue
is empty. Chunking bounds each envelope. Total memory for a call depends on
the emissions queued during the drain and retained in its output. The
queue-capacity and backpressure rules of
[the operator emission boundary](#the-operator-emission-boundary) apply to
runners and streams, not sessions. An oversized input batch is a validation
error; an oversized internal message fails the session.

**Checkpoints.** `StreamSession::new` creates an in-memory session whose job
context disables checkpointing. `StreamSession::new_with_checkpoints` and
`StreamSession::restore` require `checkpointing = true` and
`ManagedCheckpointRuntime` storage.
Fresh construction rejects a lineage that already contains a manifest. Restore
selects the highest complete v4 session epoch, requires `job_kind="session"`,
and validates the plan recovery fingerprint. Runner recovery uses manifest v4
with `job_kind="runner"` and its own connector and history participants.

On success, `StreamSession::checkpoint()` synchronously persists every
operator's opaque snapshot plus the next input sequence and watermark progress,
publishes the manifest, and returns its `Epoch`; checkpoint timing fields do not
schedule automatic session captures. Restore opens no connectors and replays no
earlier input or output. The caller resumes by pushing later batches from the
restored sequence and watermark state. An error after epoch capture begins
fails the live session. If publication already completed, that error does not
invalidate the complete epoch, which remains available to `restore`. Sessions
also publish no status or metrics. See the
[Rust reference](rust-api.md#caller-driven-stream-sessions).

**Failure.** Validation errors leave the session unchanged; the source
sequence, generated-watermark state, and watermark commit only after a
successful drain. Any later error fails the session and discards rows emitted
earlier in that call. Panics in operator dispatch and finalization are
contained and returned as `CalcFlowError::Operator { node_id, message }`, with
`message` set to `panicked: ` followed by the same bounded panic text that task
capture uses, at most 1,024 bytes. There is no task, so
`CalcFlowError::TaskPanicked` is not used. Session errors are ordinary
`CalcFlowError` values, like batch execution errors. They are not redacted
through the runner's payload-safe `StreamingError` projection, because the
caller is in-process and owns the data. Dropping a session cancels its job
token and releases every operator.

## Status and metrics

Public deterministic status and metrics projections cover task/terminal state,
source/operator/sink progress, per-edge accounting, and checkpoint request,
completion, failure, phase/alignment/total latency, state/manifest bytes,
restore latency, sink retries, orphan cleanup, and terminal outcome. Managed
runner byte counters add the newly written operator and sink objects and the
published v4 manifest when a durable publication advances to coordinator
settlement. Carried objects and separately archived source history are outside
the state byte counter.
The checkpoint status payload contains only the current epoch and phase,
participant counts, elapsed time, last completed epoch, terminal flag, failure
category, and runtime-config mismatch flag. It has no cursor/pre-commit
payload, state bytes, filesystem path, row, attribute, secret, or arbitrary
metric label. Epoch values remain status fields rather than metric labels.

Inner Join status includes each ingress's last accepted watermark, idle state,
and permanent end state. These observations come from runtime-owned progress;
non-terminal managed restore publishes them before entry acknowledgement.
Terminal-manifest recovery validates and restores each Join before operator
entry, then publishes its restored ingress observations with ended status.
It does not start data-plane handlers, reopen sources, or repeat `on_end` and
final emission. These observations add no operator checkpoint fields or layout
version. A standalone restored Join operator has no ingress progress until a
new handler context supplies it.

Operator `processing_duration` includes successful Data and watermark handlers,
including collector waits inside those handlers. The additional
`watermark_processing_duration` is the watermark-handler subset, not an
independent duration to add to the total. Python status exposes these as
`processing_duration_micros` and `watermark_processing_duration_micros`.
Failed handlers and end-of-input callbacks are not included. These elapsed
durations are not CPU-time measurements and are not additive across concurrent
operators. In particular, rolling finalization happens in the watermark
handler, not necessarily in the Data handler.

`StreamingJob::rolling_metrics()` provides a separate lifetime observation
map for Native rolling nodes. Python exposes it as `status()["rolling_metrics"]`
with integer nanosecond durations. Each node has independent Data, watermark
and end-of-input records. `started` counts callbacks immediately; finalized
work and one of `succeeded`, `failed`, `cancelled` or `interrupted` publish
together after each callback and its job-owned CPU work settle. The first
completion or Drop freezes the outcome; later cancellation or cleanup cannot
replace it. Snapshots can therefore include a started callback whose outcome
is still pending, including after its async future is dropped while CPU work
is drained. Callbacks without outstanding CPU work publish immediately at
completion or Drop. Restored jobs start fresh observations, including zeroed
entries for terminal recovery.

The finalized callback duration is divided into ten exclusive elapsed stages:
input validation, ordering proof, entity resolution, state preparation,
numeric update, history maintenance, Arrow output, budget preparation, send
waiting, and other work. Nested stage scopes pause their parent attribution;
the stage sum equals the inclusive callback duration. Send waiting measures
actual capacity awaits, including failed and cancelled waits. These wall-clock
intervals include scheduling delay and must not be presented as CPU samples
or added across concurrent operators.

An owned numeric work group has one parent `numeric_update` interval
covering dispatch, blocking-pool queueing, execution and joins. Lane CPU times
are not summed. If the async callback is dropped first, subsequent drain time
belongs to `other`; retained stage handles cannot reopen a named stage. The
inclusive callback observation ends when the owned work settles and can extend
beyond the original async operator timer. It is not necessarily a subset of
`processing_duration`. Terminal status waits for the owned work to be joined
and its actual work counters to settle.

Work counters include unsuccessful attempts and retries. Numeric row counts
include actual speculative transitions in a private lane that is later
discarded; they are not a claim about the serial prefix before failure. Late
rows rejected before ordering checks do not increment `order_proof_rows`;
`output_rows_prepared` does not prove sink delivery. Existing edge accounting
and operator timers keep their original meanings. Observations are bounded
and payload-free, with no row/key samples or per-callback history. Checked
overflow preserves the previous coherent aggregate and sets `overflowed`;
exclude that observation from performance evidence. Diagnostic overflow does
not change the application's result. The managed runner collects these
observations without a project configuration switch.

## Execution paths

For canonical ordered input and supported bounded typed Rows, Duration, and
mixed windows, rolling buffers immutable Arrow batches until finality and
computes directly from their columns. When the order key is a non-null
microsecond event time, one non-null Utf8 entity and one non-null `Int64`
or `UInt64` sequence, the ordering proof compares Arrow values in place and
row-encodes only each batch's first and last identities.

For batches of at least 1,024 rows that start with two increasing keys at
the same time, the proof can check a repeated cycle of up to 128 keys.
Strictly increasing keys within the cycle break time ties. Times must
be nondecreasing and advance strictly at every cycle boundary. The proof
checks the first cycle's keys, timestamps and string offsets before
comparing the full string payload. Both offsets and bytes must repeat
through the last row, including a partial final cycle. If any condition
fails, the usual row comparison still checks the sequence and identifies
the first violation. Comparisons across batch boundaries continue to use
encoded identities.

Whenever the only entity column is a non-null Utf8 column, whatever the
time and sequence types, entity routing assigns
batch-local IDs from the string values and row-encodes each distinct entity
once. Other key shapes use the full Arrow row encoding. The checkpoint-disabled
in-place path also keeps a rebuildable resident text-to-ID index so warm
single-Utf8 entities skip canonical re-encoding; new or missing keys retain the
canonical representation. This index is derived execution metadata, not durable
state. Its string copies and hash-table storage grow with resident entities and
are not included in the logical state charge. Both routes check the entity that
last followed the previous row's entity
before hashing a key. Only touched entities prepare transactional kernel state;
the shared compensated numeric accumulator is retained even for mean-only
outputs. Plans whose one or two
row-window numeric groups feed only one or two Float64 mean or
mean-difference outputs run a fixed-arity loop over that same state.
A single signed integer Rows sum, optionally paired with a count of the
same input and window, also has a dedicated serial loop when the batch
contains at least twice as many rows as routed entities. This includes the
integer indicators used by `all_true`, `any_true` and `count_positive`.
For a full window the loop checks the exact sum before and after eviction.
When both samples are present it can reuse the compensated mean update
without changing the valid count. Warmup, missing samples and scheduled
rebuilds use the full transition. Each output keeps its own minimum count.

A single Float64 Rows minimum, maximum, argmin or argmax uses the same
per-batch borrowing rule as signed sums. The original queues determine
expiry and tie handling. Argmin and argmax report the age of the selected
sample. A complete cycle of up to 128 entities with more than one
window of rows per entity can run one entity at a time, writing results
to their original positions. This requires a minimum sample count of at
most one, no missing values in the retained queues or input, and enough
counter capacity for the whole batch. When a counter could overflow, the
row loop preserves the original order of errors. Other column types and
mixed outputs keep their existing kernels.

A single Float64 Rows rank or quantile can use a temporary sorted array
per entity for windows of 2 through 64 rows. The batch must repeat all
entity IDs in order across complete cycles of up to 128 entities and
contain more than one window per entity. This path requires a minimum
sample count of at most one, sufficient counter capacity and no nulls or
NaNs in either the input or the retained samples. Rank counts values
strictly below the current sample, treating both signs of zero as equal.
Quantile divides this count by the valid sample count minus one and
returns null when only one sample is available. The sorted array is
discarded after the batch. The original queue retains the ordered history.

A single Rows covariance or correlation over two Float64 inputs can
borrow each touched entity once when there are at least twice as many
rows as resident entities. For complete cycles as above, finite input
pairs and a window of at least two rows, the accumulator can read outgoing
pairs directly from the batch after the first full window. Rebuilds follow
the original order. Other inputs retain the per-row queue updates.
Neither specialization starts additional workers.

Retained-history tails reuse each
entity's routed rows and walk back from the batch end only until its retention
requirements are met. Mixed windows retain the union of the row suffix and
the duration interval with an open lower bound, using widened timestamp
arithmetic.

With checkpointing disabled and deferred history, ordered Numeric batches below
the entity-lane threshold update exclusively owned resident entities in place.
Sparse undo records accumulators and evicted original samples so failed or
cancelled emission restores the prior state. A touched entity with any shared
owner falls back to the original private-copy transaction. The in-place path
retains existing queue capacity rather than adopting the smaller capacity of a
Duration clone; logical state charges continue to reflect the actual retained
representation.

A fresh checkpoint-disabled job that first commits ordered output can defer
history. In that mode, multiple floating-point numeric Duration groups on one
input column share one timestamped value queue per entity. Jobs that first
commit through the general unordered path keep their existing representation. Each group retains its own accumulator and open-lower-bound cursor.
The row budget counts each physical sample once. The byte budget includes the
queue capacity and all cursors. Lane scheduling includes the length of each
logical window. Checkpoint-enabled and restored plans use their existing
durable history and state layout.

### Serial updates for repeated keys

For a proven cycle of distinct entities in consecutive state rows, a
single numeric Rows window with at least eight slots can save one page
per entity when the batch covers the whole window after its first cycle.
The first cycle prepares writable pages and records the usual undo
entries. Subsequent cycles access the ring and its accumulator directly.
Rollback restores the saved page before undoing earlier writes. Shorter
batches, smaller windows and multiple windows keep per-slot undo entries.

For batches containing only finite values and at least two complete
windows per entity, the first full window establishes the running state.
Each later row reads the leaving sample from the input slice. Rebuilds
visit that slice oldest first. Only the final window needs to be copied
back, with the same ring head and any partial cycle accounted for.

A finite replacement with multiple retained finite samples preserves both
counts. The serial loop updates compensated sums and moments in place and
keeps the same checks for lost precision, non-finite values and scheduled
rebuilds. Single count and variance outputs bind their output builder
before the loop. Parallel eligibility and worker thresholds are unchanged.

### Periodic rolling means

A checkpoint-enabled runner can assign whole keys to its managed CPU pool
when the finalized batch repeats a complete cycle of distinct, non-null
Utf8 keys in a single partition column. Each lane retains the same keys
throughout the batch and visits each key's rows in arrival order. The runner
chooses the largest power of two in `[16, 8, 4, 2]` that evenly divides the
cycle and fits within the batch row threshold, Tokio runtime workers, and
job CPU pool. A busy numeric group, insufficient scratch space, incomplete
cycle or ineligible plan keeps the existing serial update. Synchronous
sessions always execute on the caller's thread.

For numeric Rows windows, all groups must share one input and all outputs
must be Float64 sums, means, variances, standard deviations, or numeric
differences over those readouts. The router checks key bytes and offsets
across the batch for cycles up to 128 keys. A batch needs 125,000 rows per
lane and at least 64 times as many rows per key as the longest window has
slots. These bounds limit the relative cost of copying ring pages.

The operator processes the first cycle to make touched pages writable and
record transaction metadata. Each lane works on private copies of its
keys' pages. Multiple windows share a ring with separate accumulators and
each output retains its own minimum sample count and degrees of freedom.
Dense Float64 slices skip the Arrow validity check. The NaN policy is
unchanged. Between scheduled rebuilds, single-window mean and two-window
mean-difference loops with only the sum family enabled operate directly
on contiguous finite Arrow slices without intermediate ring writes,
installing the final retained window with the exact physical ring head
before committing or falling back to ring updates on non-finite samples.
This requires at least two finite samples and no sticky NaN or infinity
counters. Missing or non-finite operands, non-finite sums and dispersion
updates use the full window transition.

For a single window with one variance output, each worker selects the
minimum sample count and degrees of freedom before processing its rows.
It uses the same dense slice eviction and compensated moments as the serial
single-window loop, including scheduled rebuilds and checks for lost
precision. Each worker checks for cancellation before its first row and
every ~1,024 rows thereafter. Mixed outputs continue to select each
statistic from its window.

Scratch admission covers private state, lane outputs and final output
buffers, including each column's validity bitmap. The operator interleaves
lane results in input order and recycles bounded lane scratch buffers within
the job's morsel owner (released on drain/close) to avoid repeated page
faults across batches. It installs updated pages only after every lane
succeeds. Each replaced ring page has one undo record. Dropping the
callback discards private results and rolls back operator-side changes.
Delivery and checkpoint formats are unchanged. All transitions count toward
`numeric_rows`. Only worker transitions count toward `numeric_parallel_rows`.

### General entity scheduling

Ordered typed plans can assign whole entities to owned CPU lanes when every
group supports the same independent owned transition and every output is
Float64. This includes Rows, Duration and mixed windows, multiple groups and
readouts under the single compensated numeric contract. The workers preserve
the plan's numeric contract and NaN policy. Scan groups and Count, integer or
Float32 outputs use the serial path. Cold and restored state can use lanes after
reconstruction from the authoritative history. A finalized batch has at least
64,000 rows and two touched entities. The lane count is the minimum of available
CPU capacity, the batch's 16,000-row work units and touched entities; fewer than
two lanes use the serial path. Routing uses incoming transitions, groups, readouts and retained
work to estimate lane balance; no lane may own more than 5/8 of that estimate.
This estimate is a scheduling heuristic, not a work quota. Unsupported shapes,
small or skewed batches and unavailable admission use the original serial loop.
Preparing a serial fallback does not repeat entity resolution or state copying.

One producer pass builds immutable lane routes. Checked storage costs select
membership bitmaps or explicit row descriptors, whichever has the smaller
payload. Workers iterate only their assigned rows in original order. Non-null
Float64 output columns reuse the producer's immutable route identity and
validated entity mapping to scatter into final owned buffers. Nullable columns
or results without that route identity retain the full ordered coverage
validation. Both representations and all output arities retain forward-only
route iteration.

Each job admits at most one numeric work group. Its checked scratch ledger
accounts for the additional declared capacities without a private byte ceiling;
it is not an allocator or process RSS limit. Explicit retained-state budgets
remain independent. Joining the CPU handles does not free this ownership while lane
results or merge scratch are still live. Each entity retains its original
transition and readout order, and a serial merge restores the original row
order. Validation, history preparation, output budgets and emit-to-commit
boundaries remain with the original operator. CPU lanes have no output,
watermark, checkpoint or state-commit authority.

Cancellation is local to the owned computation and does not set the job token.
Partial launch, task abortion and driver takeover retain the work handles and
drain them asynchronously before terminal publication. Ordinary errors do not
cancel other lanes that may still encounter an earlier row's failure;
failure selection preserves original row/check order after all lanes settle.
A selected panic resumes with its original payload only while the callback is
still active, keeping the original logical task identity. After callback Drop,
the frozen outcome remains; late panics are secondary task diagnostics and do
not revive the callback. No unfinished CPU work is detached after a timeout,
and no Tokio executor thread blocks waiting for a join.

Rolling callback metrics report `numeric_lanes_started` for successfully
registered owned lane tasks and `numeric_parallel_rows` for their attempted
row transitions. The owner settles both counts after draining the work,
including partial launches, failures and cancellation. A task cancelled before
its first row still counts as started. These counters describe actual work;
they do not measure simultaneous CPU utilization.

The same callback observations count actual scalar history-charge row visits,
columnar history-charge chunk visits, and history rows prepared for append or
eviction. Charge visits include repeated checks and exclude cache hits and
input-buffer accounting. Prepared rows include candidates later rejected by a
budget or output failure; they are not committed-row totals. Fixed counters
also identify actual typed serial, general, and owned parallel invocations,
with the parallel count settled after drain whenever at least one lane started.
Serial fallback reasons distinguish small batches, unsupported plans, CPU
capacity, preparation and partition eligibility, and owned-work admission.
These are job-lifetime attempted-work observations; a restored job starts with
fresh counters. Synchronous preparation accumulates counters locally and
publishes them in a batch before an await or callback finalization.
The call counters cover synchronous row kernels and owned entity lanes;
dedicated indicator workers retain their existing work observations. Fallback
counters describe actual entity-lane decisions and synchronous bridge fallback.

An otherwise eligible indicator plan can use the typed state table when an
input column is Boolean. For these plans the managed envelope keeps the
original indicator version so a runner can resume a prior checkpoint.
Restoring a row snapshot with retained state keeps the indicator worker and
its recurrence state for subsequent batches and checkpoints. With no emitted
rows and no state segments, the operator can still use the typed table. A
layout 7 snapshot resumes on that table, including rows waiting for a watermark.

When rebuilding typed windows from projected columnar history, the
temporary replay schema permits null placeholders for omitted columns.
Partition keys, ordering columns and retained inputs keep their declared
nullability. Live input validation and the persisted schema are unchanged.

Retained history keeps Scalar and Arrow blocks in event order. A shared
descriptor-cost policy chooses the representation for Rows, Duration, and
mixed windows; small tails can retain Scalar values without allocating a
separate Arrow table for each entity. Adjacent Scalar blocks merge by moving
their owned values, and fallback or checkpoint materialization preserves the
order of all blocks. A partial Arrow slice is copied when its
backing buffers exceed both a small byte floor and twice its logical retained
size, preventing an evicted large variable-width value from pinning the old
allocation indefinitely. This preparation and any fallible allocation happen
before output emission. Successful emission commits the prepared state and
history; failed or cancelled emission preserves the prior committed state.
Exact column-wise byte charging avoids a per-row cost vector when the complete
output fits the edge budget. Oversized output still uses exact chunk limits.
Retained-state bytes use the existing charge rules for each representation.
Representation selection and materialization can therefore change the logical
byte charge for the same retained values; caches must agree with the full
charge of the current representation before budget admission.

Overlapping, unordered, or late envelopes and
unsupported window/type shapes use the general path. Checkpointing
materializes pending buffers and retained histories into the durable layout;
watermark, lateness, duplicate, null, output-budget, and recovery semantics
are enforced on both paths.

Column-only stream projections reuse Arrow arrays without SQL planning.
Eligible single-input, row-local stream expressions and SQL reuse compiled
immutable DataFusion expressions for arithmetic and filtering. A simple
[two-column SQL filter](sql-datafusion-performance.md#uint64-filter-predicates)
can run the compiled steps on the first batch after planning. Other eligible
SQL queries start reuse on the next batch with the same query, alias, exact
Arrow schema (including metadata) and partition count. Evaluation uses the
planned output schema and SQL visible-slice collection limits. The cache
holds at most eight templates and no input rows. Filter state is fresh on
each call. A parallel filter can reuse cleared output vectors within a job
after the last reader releases them. The 4 MiB idle capacity per job includes
[reservations for regularly spaced matches](sql-datafusion-performance.md#uint64-filter-predicates).
Selected UDFs, non-immutable functions,
non-row-local plans, limits, ordered scans and unsupported templates retain the
SQL path. SQL fallback can bind input-free templates when the query,
aliases, exact schemas and effective partition count match a plan made
only of data-independent operators over in-memory scans. Joins plan
every call. For an [eligible bounded stream sort](sql-datafusion-performance.md),
each call builds a fresh sort over the new input. Compiled evaluation checks
cancellation/deadlines at record boundaries
and before emission, yielding between multiple input record batches.
Runner callback metrics cover both execution paths. The long-lived
runtimes used by SQL, snapshot SQL and expression stream operators skip
per-query history, including diagnostic plan text. Direct
`BatchOperator::process` calls on SQL and expression operators share that
private runtime. Compiled batch plans use a separate run-scoped runtime.
Single-partition snapshot SQL with one alias and no selected UDFs can
reuse a bare, unordered memory scan without a fetch limit. Only the
empty scan survives. Each replacement supplies its own batches and pays
the current output limits. Other snapshot queries plan each replacement.

The Python connector bridge dispatches ready callbacks through one
job-scoped wakeup, yielding after at most 64 requests. Native coroutines may
start eagerly on the captured Python loop when no custom task factory is
installed; arbitrary awaitables and custom factories keep their scheduling
policy. Completed futures return without another completion-callback turn.
Per-request context copies, cancellation ownership, source polling order, and
bounded runtime backpressure remain in force; the bridge does not prefetch
source events.

The runner can pair adjacent Native rolling and exact column-only projection
nodes in one physical Tokio driver. Eligibility requires one connecting edge,
an exact input schema and an internally proven column-projection output,
no extra ingress or rolling fan-out, and no declared or selected UDF. An
explicit output schema must match the proof. An omitted output schema preserves
the declared port contract and project fingerprint. Computed expressions and
filters can use the [managed single-worker chain](#operator-tasks-and-barrier-alignment)
when they meet its admission conditions. Pairing retains both logical task IDs,
ports, bounded channels, entry acknowledgements and checkpoint/terminal
participants. Public task counts describe logical tasks.
If one paired member settles before its companion, both logical registrations
remain counted until the shared driver is joined. Terminal convergence clears
the registrations.

The qualified pair's shared driver records each member's wake requests and
gives a ready downstream member priority at each scheduling decision. It polls
each member at most once per driver poll. If upstream wakes downstream before
downstream has been polled in that turn, downstream can run in the same turn;
new wake requests for an already polled member remain pending for a later turn.
Other internal paired tasks retain their existing downstream-first driver.
The wake state owns flags and a parent waker, not child futures or stream
payloads. Completion or destruction closes it and releases the parent waker;
late child wakes cannot reactivate a completed pair.

Each member cooperates after at most two immediately ready data messages and
after every complete control message,
so a downstream watermark can finish before the next large rolling callback
starts. A receive that actually suspends supplies a natural handoff and resets
the data budget. Otherwise, an exhausted budget yields before dispatching the
next successfully received message, holding at most that one message. Explicit
EOF retains its immediate handoff. An already selected receive error returns
without a new yield or cancellation check that could replace it.
It adds no yield between output emission and the rolling state's commit.
Existing FIFO, watermark, barrier, cancellation and error ownership remain in
force. A task that has already settled keeps its recorded outcome if its
paired driver is subsequently aborted.

### Columnar cross-section execution

For exact timestamps, `CrossSectionOperator` can process Arrow columns
directly. It requires a non-null UTC microsecond event time, one Utf8 entity
key, one non-null UInt64 sequence key, Float64 measures and supported flat
Arrow payloads. A regression predictor may be Float64 or UInt64. Regression
converts the predictor to Float64 for arithmetic only. Identity and ordering
checks retain the original sequence values.

Batch execution checks order by time, entity and sequence within and across
records. With nondecreasing time it can reorder ties before grouping. One
qualifying record can share its Arrow buffers. Multiple records are checked
before concatenation. Batch execution also supports a
single Utf8 partition key, ordering rows by partition within each timestamp
while preserving identity order inside each partition.

When a strictly increasing sequence of non-null Utf8 entities repeats, the
operator checks the bytes and relative offsets across the record, including
a partial final cycle. Time must never decrease and must advance strictly
at each cycle boundary. Otherwise the operator checks the full ordering key
at time ties.

Columnar streaming accepts unpartitioned input with nondecreasing time.
Both modes can reorder rows within a timestamp by entity and sequence. When
every timestamp contains the same sequence of distinct non-null entities,
the operator can reuse one
permutation after verifying the complete record and timestamp boundaries.
Other inputs retain per-group sorting and duplicate checks.

For each measure, the operator prepares only the statistics or ordering needed
by the requested outputs. Ranking, percentile and selection share sorted
indices and tie boundaries. A strictly increasing group without nulls or
NaNs uses row positions directly, including for winsorization endpoints.
For a measure with no order statistics, mean, demean, z-score and mean fill
share a direct scan of the Arrow slice and write to typed output builders.
Only z-score needs the sum of squared deviations on this path. Mean fill
can reuse an input column with no nulls.
A single unpartitioned mean uses a dedicated accumulator and broadcasts
the result to all rows in the group.

Streaming admits `error` and `drop` late-row policies with zero allowed lateness
and input strictly beyond the current watermark. It keeps pending Arrow rows
within the configured state budget and may join a bounded single-timestamp
tail to advancing input. A watermark emits the closed timestamp prefix. The
operator can retain one compact final group in Arrow and materializes state
into the general grouped representation when more groups remain. End of input
can emit pending Arrow rows directly. Checkpoint capture materializes pending
rows in the existing cross-section Arrow IPC layout.

Inputs outside columnar admission use the general grouped path, including
fixed buckets, partitioned streams and late side output. Watermarks stop at
the first open group when the last closing time is representable. Otherwise
the operator checks closing times in order to report the first overflow.
Both paths share group finality, canonical output order, late-row handling
and duplicate identity checks.
See [cross-section groups](architecture.md#cross-section-groups).

## Progress and replay

The runtime prepares each source policy during whole-job preflight. Coordinated
jobs route raw source data/control through one job-scoped progress driver. That
driver alone owns the logical clock, binding/local/global ordering, finite
inbox fences, timer heap, idle epochs, aggregate progress and completion receipts.
Managed live jobs retain checked trace coordinates and incremental cumulative
admission/drain/terminal/settlement counters without retaining completed trace
records. The `trace_records` counter still counts all committed records during
the process lifetime; it does not report a retained buffer size. Admission and
drain transactions therefore do not copy the complete past execution, and
status does not rescan that history. Explicit record/replay drivers continue to
retain a lossless execution trace.
Multi-ingress progress uses the minimum watermark of known active inputs; idle
and ended inputs are excluded. Data and legal watermarks reactivate before
processing, and all-ended emits one plain `EndOfInput` without a sentinel
watermark. Stateful operators may maintain a more conservative output
frontier; ASOF retains idle input progress and applies the strict closure
contract described under [operator tasks](#operator-tasks-and-barrier-alignment).

A checkpoint-disabled job with exactly one source and source-provided watermarks
uses the source task's direct fan-out instead of allocating a progress-driver
task. This path retains cursor/order checks, repeated-watermark suppression,
FIFO data/control, source metrics, and the public job-level watermark. Generated
or disabled watermark modes, multiple sources, recovery, and checkpointed jobs
retain the coordinator and its timer/receipt protocol.

For a record/replay driver, the crate-private transient snapshot captures the
exact prepared/config,
upstream cursor/control, trace, gate/fence, allocator, aggregate, and timer
coordinate only at a receipt-quiescent boundary. Restore requires paused
upstreams at exact captured positions and field-for-field equality before any
state or runtime side effect is installed. This remains an in-process replay
surface, not the durable format. A managed live driver rejects this operation
because it has no complete replay prefix. The checkpoint runtime separately
projects
only bounded semantic source and operator progress into manifest entries and
reconstructs fresh process-local trace, receipt, and timer coordinates during
recovery. Fresh and durably restored managed jobs both use bounded live trace
storage; their source cursor, sequence, watermark and idle/end facts continue
to come from the manifest.

The progress driver forwards old/equal/new event-time rows unchanged. It
neither classifies nor drops late rows and exposes no late-row runtime metric.

## Window state and storage

The public Rust surface includes a data-only `WindowSpec` for fixed UTC
tumbling and hopping windows and `WindowAggregateOperator`. Its batch lifecycle
uses fresh temporary accumulators and finalizes the complete input; the stream
lifecycle retains state until real watermark closure or EOF.
The compiler validates geometry, overlap, exact event-time/group types,
aggregate combinations, output names, state layout, and deterministic
configuration fingerprints before source open. Supported aggregates are
`count`, `sum`, `min`, `max`, and `avg` over the supported type
matrix; decimal, session,
early-trigger, allowed-lateness, update, and retract forms remain unavailable.

Execution retains deterministic per-window accumulators in
`(window_start, window_end, G1 group key)` order for both tumbling and hopping
windows. `count` ignores null operands and uses checked `u64` addition. `min`
and `max` ignore nulls and apply the existing scalar total comparison,
preserving exact floating values and bits for NaNs, infinities, and signed zero
as well as the supported string and temporal types. A valid group row creates
window state even when all aggregate operands are null, so that group still
emits count zero and null extrema. No empty window is invented.

For tumbling windows with one Utf8 key and one Float64 sum, the serial
operator can recognize a repeated sequence of distinct keys. It checks the
key bytes and row boundaries, including the final partial block. Ordered,
non-null microsecond timestamps must place whole key cycles in each window,
and every sum operand must be present. Eligible records use one compensated
accumulator per position in the cycle and continue existing sums across
batches. Other shapes use the ordinary resolver.

When [key sharding](streaming-guide.md#opt-in-to-window-key-sharding) is
enabled, non-null grouped sums can merge the four ordered prefixes directly
into output chunks. Preflight and delivery use the same key order as snapshot
capture. On a large partial close, the operator can rebuild pending creation
marks from the surviving keys if all changes are new in this epoch and no
deletions are pending.

Null event times are dropped and counted separately. A row-window assignment
is late only when `window_end <= WM_in`; a hopping row can therefore update open
assignments while dropping its closed assignments, with unchanged late metrics.
Watermark and end handlers emit one final value per non-empty window before
runtime-owned control forwarding and preserve checked operator-owned sequences
across snapshot/restore.

`StateBudget::max_rows()` limits the number of open `(window bounds, group)`
pairs. `StateBudget::max_bytes()` limits the logical charge for retained
accumulators and keys. Before committing an input batch, the operator checks
the candidate state against both limits. If either limit is exceeded, the
operator discards the entire update.

When windows close, the operator splits the output into chunks that fit the
effective output `EdgeBudget`. It releases the state charge for those windows
only after all chunks are accepted. If chunking or delivery fails, the operator
restores all windows selected for closure. The state charge, progress, metrics,
terminal state and pending checkpoint operations remain unchanged.

Each accepted chunk consumes one output sequence number. A preflight failure
or rejection of the first chunk consumes none. If a later chunk is rejected,
downstream retains the chunks it already accepted. Retrying the close can
emit those rows again, starting at the next unused sequence number.

Floating `sum` and `avg` use compensated accumulation. Their checkpoint
segments use physical layout 2 with separate sum and correction columns;
recovery accepts existing layout 1 segments, initializes their missing
correction to zero, and rewrites live windows as a layout 2 base at the next
checkpoint. Compatible continuation after restore is bit-identical to
uninterrupted execution, including subsequent output and checkpoint bytes.
New snapshots use per-window layouts 1 and 2. The public operator state
capability is version 1.

The public state surface consists of immutable `StateHandle` values, native
v4 `SourceHistorySegmentHandle` references, lineage-exclusive `StateBackend`
sessions, `LocalStateBackend`, and the strict canonical `CheckpointManifest`
data model. The local backend stages, syncs, re-reads, checksum-validates, and
atomically publishes segments before a manifest can reference them. Runner
checkpoints instead use internal manifest v4 and native v4 object storage as
their durable recovery truth; legacy v3 runner manifests are rejected. Cleanup
is reachability-based and fails closed on links or unexpected files.

## Public and private surfaces

Public: `StreamingRunner`, `StreamingJob`, `ManagedCheckpointRuntime`,
`StreamSession`, `SessionWatermark`, `SessionOutput`, source
and sink connector/binding types, status/outcome projections, the
`StreamMessage` handle and `StreamMessageKind`, the typed
`EventTime` and `Epoch` values, `StreamJobContext` and
`StreamOperatorContext`, the `StreamOperator` and `StreamCollector` traits,
`OperatorStateSnapshot`, `EdgeCollector`, and the compiled plan types
(`StreamExecutionPlan`, `StreamRequirements`, `DeliveryGuarantee`,
`StreamRuntimeConfig`, `EdgeBudget`). The bounded-edge surface is also public:
`edge_channel`, `EdgeSender`, `EdgeReceiver`, `EnvelopeCost`, and
`ChannelMetrics`. `CalcFlowError::TaskPanicked` is public because the error
enum is public and non-exhaustive. Operational instances come from the private
task and supervisor paths; public job controls are checkpoint, shutdown,
cancel, wait, and payload-safe status observation.

Crate-private: the message representation and the four control constructors,
the compiled-operator representation, the late-row recorder, internal source
cursor/binding representations, the channel-backed operator collector,
source/operator/sink tasks and progress snapshots, scoped task contexts,
whole-job preflight, the task supervisor, checkpoint coordinator/transaction
internals, raw status and metrics, the runner-scoped reaper, and the session
edge queues and caller-driven operator drivers.

Runtime-owned control-message and transaction internals do not appear in
project-v3 documents. Python binds the public continuous facade and
`StreamSession`. Runners and durable sessions use internal manifest v4 through
`ManagedCheckpointRuntime`; native source history exposes
`SourceHistorySegmentHandle` while its storage protocol remains internal.


See [verification](../verification.md#streaming-stress-and-soak-checks) for the
stress and checkpoint-restart harnesses. These checks provide implementation
evidence; the contract above does not claim results for any particular run.

Next: [symbolic compiler design](../symbolic-design.md).
