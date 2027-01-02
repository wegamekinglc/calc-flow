# Continuous streaming guide

[Table engine](README.md) / [Streaming engine](streaming-engine.md)

Use `TableExpr.stream` to consume an async source as Arrow results, or
`Program.stream` for named output events. One native job executes the expression
and SQL graph and retains state across batches. Enter the result owner with
`async with`, and consume it with `async for`.

For durable restart and delivery controls, compile the declaration and bind
explicit sources, sinks, and managed checkpoints. This guide covers both
convenience streams and application-owned connectors. For Kafka, PostgreSQL, MySQL, ClickHouse,
HTTP, WebSocket, files, and Parquet, combine it with the
[connector and stream-project guide](connectors/README.md).

On this page:

- [Choose batch or stream](#choose-batch-or-stream)
- [First Python continuous job](#first-python-continuous-job)
- [Native Table indicators](#native-table-indicators)
- [Named streaming outputs](#named-streaming-outputs)
- [Stock account positions](#stock-account-positions)
- [Account market values](#account-market-values)
- [Complete-replacement snapshot SQL](#complete-replacement-snapshot-sql)
- [Version-aligned snapshot SQL](#version-aligned-snapshot-sql)
- [Materialized Arrow inputs](#materialized-arrow-inputs)
- [Route late rows](#route-late-rows)
- [Stream ownership and SQL boundaries](#stream-ownership-and-sql-boundaries)
  - [Migrate a checked Int64 absolute-value callback](#migrate-a-checked-int64-absolute-value-callback)
- [Explicit connectors and recovery](#explicit-connectors-and-recovery)
- [Source contract](#source-contract)
- [Watermark policies](#watermark-policies)
- [Event-time windows](#event-time-windows)
- [Sink contract](#sink-contract)
- [Delivery requirements](#delivery-requirements)
- [External provider lifecycles](#external-provider-lifecycles)
- [Static inputs](#static-inputs)
- [Bounded event-time Join](#bounded-event-time-join)
- [Bounded backward ASOF Join](#bounded-backward-asof-join)
- [Checkpoints and recovery](#checkpoints-and-recovery)
  - [Upgrade Python sessions with shared expressions](#upgrade-python-sessions-with-shared-expressions)
  - [Inspect an offline checkpoint](#inspect-an-offline-checkpoint)
  - [Verify checkpoint objects](#verify-checkpoint-objects)
  - [Export a checkpoint backup](#export-a-checkpoint-backup)
  - [Rehearse a checkpoint upgrade](#rehearse-a-checkpoint-upgrade)
- [Job lifecycle](#job-lifecycle)
- [Runtime tuning and backpressure](#runtime-tuning-and-backpressure)
  - [Cross-section execution choices](#cross-section-execution-choices)
- [Native array sequence recovery](../array-engine/sequence-recovery.md#native-array-sequence-recovery)
- [Status and diagnostics](#status-and-diagnostics)
- [Production checklist](#production-checklist)
- [Restricted replacement aggregates](#restricted-replacement-aggregates)

## Choose batch or stream

Use `cf.compute` or `Program.collect` when all inputs are available and you want
Arrow tables. Compile an explicit batch plan when you need `RunResult` diagnostics
or owned plan state. Use `TableExpr.stream` or `Program.stream` when sources
arrive over time and the calculation must retain state between batches.
Use `Program.compile_stream()` with explicit bindings and a stable
`ManagedCheckpointRuntime` when connector-backed state must survive process
restarts or the application owns transactional delivery.

Use `TableExpr.session()` or `Program.session()` when the application already
holds each input batch and needs the rows it closes returned by the same
synchronous call, for example in a request handler or a replay loop. A session
runs one compiled plan on the calling thread, with no source, sink, or job
tasks. By default it keeps state in memory. Pass
`options=cf.RunOptions(checkpoint_directory=path)` for durable v4 checkpoints.
Set `restore=True` in the options to resume the highest complete session epoch,
then supply later input batches. A session admits one dynamic input feeding
rolling, cross-section, row-local expression, and union stages. Use a stream
for async sources, several dynamic inputs, other operators, status observation
or bounded queue backpressure. Use an explicit runner for connector and sink
delivery contracts.
Start with the [synchronous session example](../../examples/37_stream_session.py).
See [stream sessions](python-api.md#stream-sessions) and
[session watermarks](#session-watermarks).

For one ordered floating vector, use
[`ArrayExpr.session()`](../array-engine/python-api.md#native-array-sessions) and push
`NativeArray` chunks directly. The same rolling or EWMA declaration can run
against complete history with `collect_array`. Both table sessions and
array sessions use explicit v4 checkpoint capture and caller-supplied
continuation.

Batch and stream plans are intentionally different types. A batch plan cannot
be passed to `StreamingRunner`, and a stream plan cannot be executed with
`execute()`.

## First Python continuous job

[33_streaming_pipeline.py](../../examples/33_streaming_pipeline.py) composes a
price delta, a rolling mean of that delta, and SQL projection in one pipeline:

```python
from __future__ import annotations

import asyncio

import pyarrow as pa

import calc_flow as cf

SCHEMA = pa.schema(
    [
        pa.field("ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("price", pa.float64(), nullable=False),
    ]
)


async def batches():
    for ts, prices in [([1, 2], [10.0, 12.0]), ([3, 4], [15.0, 14.0])]:
        yield pa.table({"ts": ts, "symbol": ["a", "a"], "price": prices}, schema=SCHEMA)
    await asyncio.Event().wait()  # Keep the input open: output must not wait for EOF.


def features(t: cf.TableExpr) -> cf.TableExpr:
    delta = cf.ts.delta(t["price"])
    return t.select(delta=delta, mean_delta=cf.ts.mean(delta, window=cf.rows(2)))


async def main() -> None:
    source = cf.table_input(
        "quotes",
        schema=SCHEMA,
        entity_by=("symbol",),
        event_time="ts",
        sequence_by=("ts",),
    )
    output = source.pipe(features).sql("SELECT delta, mean_delta FROM input")
    tables = []

    async def collect() -> None:
        async with output.stream(batches()) as results:
            async for table in results:
                tables.append(table)
                if sum(batch.num_rows for batch in tables) >= 3:
                    break

    await asyncio.wait_for(collect(), timeout=5)
    actual = pa.concat_tables(tables).to_pydict()
    if actual != {"delta": [None, 2.0, 3.0], "mean_delta": [None, 2.0, 2.5]}:
        raise RuntimeError(actual)


if __name__ == "__main__":
    asyncio.run(main())
```

The first price in the second source batch uses the previous batch's price,
producing delta `3.0`. The nested rolling mean also retains history. Both state
stages live in one native stream job. The source stays open after two batches;
the consumer receives the first three rows before EOF and then exits. The
checked deltas are `[None, 2.0, 3.0]`, with means `[None, 2.0, 2.5]`. Context
exit cancels the waiting source and cleans up the job.

The input schema and ordering are declared once. Nondecreasing event times let
the default watermark close timestamps below the latest observed time. Here
time 4 remains buffered behind watermark 3. Equal timestamps may span batches;
they remain open until progress proves them complete. Select an explicit
[watermark policy](#watermark-policies) for unordered or source-provided progress.
Native finality rules still determine emission; one input batch need not produce
one output table.

## Named streaming outputs

[34_streaming_outputs.py](../../examples/34_streaming_outputs.py) branches one
logical source into independent calculations:

```python
from __future__ import annotations

import asyncio

import pyarrow as pa

import calc_flow as cf


async def batches():
    yield pa.table({"value": [1, 2]})
    yield pa.table({"value": [3]})


async def main() -> None:
    source = cf.table_input("events", schema=pa.schema([("value", pa.int64())]))
    program = cf.Program(
        "branches",
        mode="stream",
        outputs={
            "double": source.select(value2=source["value"] * 2),
            "large": source.filter(source["value"] >= 2).select("value"),
        },
    )
    values = {"double": [], "large": []}
    async with program.stream({"events": batches()}) as results:
        async for output in results:
            values[output.name].extend(output.table.column(0).to_pylist())
    if values != {"double": [2, 4, 6], "large": [2, 3]}:
        raise RuntimeError(values)
    print(values)


if __name__ == "__main__":
    asyncio.run(main())
```

`Program.stream` takes a mapping keyed by declared input names and yields
immutable `StreamOutput` events. Each event contains `name` and `table`;
the example routes them by name and checks `double=[2, 4, 6]` and `large=[2, 3]`.
The stream preserves each output's order without promising a total order
between independent outputs or synchronized dictionaries across branches.
The example accumulates values for verification; that is not required by the
stream interface.

## Stock account positions

[30_streaming_stock_positions.py](../../examples/30_streaming_stock_positions.py)
composes `filter` for real trades, a signed quantity projection, and SQL
`GROUP BY account, stock` with `SUM(delta)` in a streaming `Program`.

Run it from the repository root:

```bash
uv run --no-sync python examples/30_streaming_stock_positions.py
```

The defaults are 10,000,000 business-flow rows, 100 accounts, 100 stocks, and
1,000 rows per batch. There is no sleep between batches and no fixed execution
deadline. Override `--rows`, `--accounts`, `--stocks`, or `--batch-size` for a
smaller run, for example:

```bash
uv run --no-sync python examples/30_streaming_stock_positions.py --rows 80 --accounts 2 --stocks 2 --batch-size 4
```

The native runtime updates per-group accumulators with newly arrived rows
and emits full current-position snapshots. Signing quantities before the SQL
stage leaves a plain grouped Int64 `SUM(delta)`, which uses the native
incremental aggregate path. Python receives Arrow tables directly;
there is no Python position cache, row loop, timestamp, or watermark adapter.
Each output is a full snapshot, including unchanged groups and positions that
return to zero.

The six input columns are `account` (account name), `stock` (stock name),
`quantity` (nonnegative Int64 shares), `side` (`"buy"` or `"sell"`), `price`
(Float64), and `flow_type` (`"trade"` for real executions; other types are
filtered out). The demo uses valid non-null rows. Prices do not enter the
position calculation. Replace `trade_batches` with your async Arrow source.

Initialization supplies one zero-quantity seed per configured account/stock
pair, tagged `"trade"` only to pass through the same filter. These are
initialization rows, not broker executions. With the defaults, 10,000 seeds
arrive in ten batches before the 10,000 business-flow batches, all of size
1,000. The ten million business rows exclude these seeds. Once initialized,
all 10,000 account/stock pairs are visible at zero.

The lazy feed slices a reusable Arrow template rather than allocating ten
million rows at once. It deterministically covers every account/stock pair,
with 200-share buys, 100-share sells, and 80% real trades, 10% orders, and 10%
cancellations per complete template.

The example consumes every native snapshot and prints only the final position
table, followed by `total elapsed: ... s`. Timing covers data preparation,
plan construction, execution, and cleanup, excluding final console rendering.

This example disables checkpointing and resets to zero on each invocation.
It counts every real-trade row once per arrival, so upstream redelivery would
be counted again. Use explicit replayable source bindings and stable managed
checkpoints when positions must survive process restarts; see
[checkpoints and recovery](#checkpoints-and-recovery).

## Account market values

[31_streaming_account_market_values.py](../../examples/31_streaming_account_market_values.py)
adds an independent quote stream to the stock-position calculation:

```bash
uv run --no-sync python examples/31_streaming_account_market_values.py
```

Defaults are 10,000,000 business-flow rows, 100 accounts, 100 stocks, and
10,000 quotes (100 updates per stock). Both streams use batches of 1,000
rows with no sleep. The trade stream additionally starts with 10,000
zero-position seed rows, also batched by 1,000. Trade data comes from the
same lazy Arrow generator as the position example. For a smaller run:

```bash
uv run --no-sync python examples/31_streaming_account_market_values.py --rows 10000 --accounts 10 --stocks 10 --batch-size 1000 --quote-rows 1000
```

The trade stream uses the same six business fields and real-execution filter
as the position example. The quote stream has `stock` (String), `latest_price`
(Float64), and `timestamp` (`timestamp[us, UTC]`). Quote timestamps identify a
unique update per stock. The example deliberately delivers older quotes
after newer ones; `LAST_VALUE(latest_price ORDER BY timestamp)` selects the
price at the greatest timestamp rather than the last arrival.
The SQL is unchanged: omitted direction resolves to `ASC NULLS LAST`, and
omitted null treatment means `RESPECT NULLS`. The generated quotes have no
nulls or complete timestamp ties. With other feeds, a null timestamp sorts
last and a winning null price remains null; equal complete ordering tuples
keep the first encountered winner. Declare an additional business sequence
in SQL's ordering tuple when that is the intended tie rule; see
[ordered LAST_VALUE](#compact-ordered-last_value).

One owning streaming `Program` connects cumulative positions and latest quotes
to a native `cf.snapshot_sql` valuation and the `market_values` output:

```python
values = cf.snapshot_sql(
    "SELECT p.account, SUM(p.position * q.latest_price) AS market_value "
    "FROM p LEFT JOIN q ON p.stock = q.stock "
    "GROUP BY p.account ORDER BY p.account",
    p=positions,
    q=latest,
)
```

Once both aggregates have produced their first snapshot, every new position or
quote snapshot triggers `SUM(position * latest_price)` per account.
A new quote revalues existing holdings even when no new trades arrive; a trade
uses the latest price received so far. Intermediate quotes are used while the
sources remain open. Older quote timestamps cannot roll the price back.
The update unit is an Arrow batch/native snapshot. If a quote batch contains
several updates for one stock, that batch's greatest timestamp supplies its
price; the example does not emit one valuation per row within the batch.

`market_value_stream(trades, quotes)` owns the job through `async with` and
yields an async iterator of account-value tables. Exiting the context closes
both sources, including when the consumer stops before EOF. The CLI consumes
every intermediate valuation and keeps only the last table for printing.
Each valuation uses the latest available relation from the other branch. This
does not define an atomic arrival order or an event-time cut across sources.
The native job owns all three states and their lifecycle; Python only consumes
valuation tables. The join and account sum are planned and recomputed over
current positions and prices on every update. Position state uses compact
incremental grouped sum.
Ordered `LAST_VALUE` keeps one winner and its ordering tuple per stock without
retaining quote history. The example explicitly requires compact execution:

```python
cf.StreamRuntimeConfig(
    checkpointing=False,
    edge_budget=cf.EdgeBudget(100_000, 64 << 20),
    sql_compact_state_budget=cf.StateBudget(100_000, 64 << 20),
    sql_snapshot_state_budget=cf.StateBudget(200_000, 128 << 20),
)
```

Each aggregate node independently allows up to 100,000 live groups and 64 MiB
of conservative owned-state charges: `(account, stock)` groups for positions,
stock groups for quotes. Increase the limits for larger key sets; exceeding
either limit fails the job. The example leaves `sql_state_budget=None`, so
there is no cumulative input quota. The compact budget does not cap process
RSS. The snapshot node separately allows 200,000 rows across its latest
relations and 128 MiB of conservative owned charges, including candidates and
checkpoint captures. Every complete aggregate result and valuation must fit
the 100,000-row / 64 MiB edge limit; it cannot be sliced into replacement
messages. These are illustrative limits, checked with small inputs, not a
validated capacity guarantee for the defaults or arbitrary key sets. Both
aggregates still emit complete snapshots with O(keys) output work per update.
Checkpointing is disabled, so each invocation starts from zero. Durable
restart needs an explicit runner, replayable bindings and a stable state root;
the MVP rejects ExactlyOnce for the valuation output.

The output has one row per known account, with `account` and `market_value`.
Zero-quantity seeds retain accounts without executions. Quotes cover every
stock in the position table. Every position contributes its quantity times
the latest price, including zero positions. The default run produces 100
account rows. Execution prints only the final table and total elapsed time,
including data preparation, both streams, every live valuation query, and
awaited cleanup. Console rendering is excluded.

## Complete-replacement snapshot SQL

For the Program-wide `with_update_semantics("latest_relation")` choice, supported
snapshot transforms, and mandatory preflight, see
[explicit relation updates](relational-frontends.md#explicit-relation-updates).
The default ordinary SQL interpretation remains `legacy_append`.

`cf.snapshot_sql(query: str, /, **tables: TableExpr) -> TableExpr` is a
stream-only, read-only DataFusion query over one or more named latest
relations. Aliases must be valid SQL identifiers without case-insensitive
duplicates, and each input requires a fixed Arrow schema. It emits a new row
lineage without inherited temporal ordering. Outputs currently connect
directly to sinks; expressions or other operators after this node are rejected.
For append streams, named `cf.sql` declarations accept one alias or the
[exact-schema UNION ALL subset](relational-frontends.md#same-schema-union).
`TableExpr.sql` remains the single-table interface. Low-level
`PipelineBuilder.sql` creates a native SQL operator with one stream alias;
it does not perform the symbolic UNION ALL lowering. Named `cf.sql` and
`PipelineBuilder.sql` accept multiple aliases in batch mode.

Each incoming data Batch replaces one alias's **entire** relation; all of its
RecordBatches belong to that replacement. An empty table initializes or clears
the relation. No output is emitted until every alias has received data;
uninitialized and initialized-empty are distinct, including after recovery.
Every subsequent update runs the query using the latest available relations
and emits a complete result, even when empty or unchanged. Idle does not clear
or recompute. EOF retains that alias's last relation for the remaining inputs;
EOF without any data leaves it uninitialized. Final EOF emits no extra result.
This is neither a delta JOIN nor a cross-source event-time atomic snapshot.

Inputs and complete outputs must fit every traversed `EdgeBudget`, including
the aggregate-to-snapshot edge. Oversize messages fail whole: no fragment
reassembly is available. Convenience materialized Arrow inputs feeding a
snapshot ingress, including through row-local expressions, are delivered as
one whole relation. An explicit `SourceBinding.from_arrow` is rejected on that
path because it slices tables. It remains usable upstream of append aggregates,
as in the account example. Custom sources must yield complete relations at a
snapshot ingress; ordinary async iterables provide no replay.

`StreamRuntimeConfig.sql_snapshot_state_budget` defaults to `None` and applies
independently to each snapshot node. `max_rows` counts all aliases' current
rows after replacement, rather than historical input. `max_bytes` charges
owned Arrow backing, metadata, handles, candidates and held encoded captures
while installed state remains alive. Slices may retain larger backing buffers.
DataFusion execution, serialization scratch and edges use separate reservations;
this is not an RSS cap. The old input and compact SQL budgets are independent.
Successful emission precedes state commit; failed or cancelled emission releases
the candidate. Downstream delivery already performed cannot be rolled back.

For durable restart, use `program.compile_stream()` with `StreamingRunner`,
capable replayable `SourceBinding` values, explicit sinks and a stable
`ManagedCheckpointRuntime` root. The managed cut includes both upstream
aggregates and every snapshot alias's initialization flag and relation.
Snapshot state uses its independent layout/accounting version 1 and replacement
identity; restore checks the query, aliases, schemas, engine identity, digests
and current budgets before installing state. Unknown or corrupt state fails
closed. Existing append-SQL layouts 3/4/5 keep their compatibility rules.
Temporary convenience checkpoints cannot turn an iterable into a replayable
source. MVP delivery requests through `snapshot_sql` reject ExactlyOnce before
sources open; unrelated outputs keep their existing proofs. See
[explicit connectors and recovery](#explicit-connectors-and-recovery) and the
[native state contract](snapshot-sql-native.md).

## Version-aligned snapshot SQL

Use `cf.aligned_snapshot_sql(query, /, **tables)` when a read-only SQL query
must see the same application version for every alias. Declare each alias
with a direct `cf.table_input` and an exact Arrow schema. Bind each input
directly to a lossless, exactly replayable `SourceBinding` in a
`StreamingRunner`. Rust callers use `SnapshotSqlOperator::new_aligned` and
Project v3 uses the `aligned_snapshot_sql` operator kind.

Each source emits one complete relation per observed version and sets a
shared unsigned 64-bit integer `cut_id` in Batch metadata, for example
`cf.Batch.from_pyarrow(table, {"cut_id": 42})`. An empty table still contributes
to its cut. IDs must increase strictly on each input and may have gaps when
all inputs omit the same IDs. A duplicate or regression, an input advancing
past an observed cut it missed, or EOF that leaves a cut incomplete fails the
job. Idleness has no effect on alignment.

The operator emits one complete Batch when all aliases have supplied the
earliest pending cut. Sink batches carry its `cut_id` in metadata. Use
`ORDER BY` in the query when row ordering matters. Inputs and outputs must fit
their edge budgets, and outputs connect directly to sinks with at most
at-least-once delivery.

The operator can hold up to 64 pending cuts. Its default state budget is
1,000,000 rows and 64 MiB of owned state per node. Override the row and byte
limits with `StreamRuntimeConfig.sql_snapshot_state_budget`. The row budget
counts all pending relations and the incoming candidate. The byte budget
includes Arrow backing, metadata, and held checkpoint segments.

Managed v4 checkpoints save pending relations, per-input progress, and the
last emitted cut. On restart, each source resumes at its saved cursor and
must reproduce the same cut IDs and relation contents. Changing from
`snapshot_sql` to `aligned_snapshot_sql` requires a new checkpoint lineage.

## Route late rows

`cf.with_late_output(value, /, *, allowed_lateness_micros=0)` returns an
immutable `LateOutputs` pair. Its `output` and `late` are two `TableExpr`
references to one native rolling or cross-section state node. Name both in a
`Program`, and drain its single iterator. Each branch applies backpressure;
consuming only the normal branch is rejected before the source opens.

This complete example runs with the current Python package. Save it as
`late_demo.py`, then run `python late_demo.py` or `python -O late_demo.py`:

```python
import asyncio
from datetime import datetime, timedelta, timezone
import pyarrow as pa
import calc_flow as cf

base = datetime(2026, 1, 1, tzinfo=timezone.utc)
schema = pa.schema(
    [
        pa.field("ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("seq", pa.uint64(), nullable=False),
        pa.field("x", pa.float64()),
    ]
)
events = cf.table_input(
    "events", schema=schema, entity_by=["symbol"], event_time="ts", sequence_by=["seq"]
)
calculation = events.with_columns(avg=cf.ts.mean(events["x"], window=cf.rows(2)))
routed = cf.with_late_output(calculation)
program = cf.Program(
    "late-demo",
    mode="stream",
    outputs={"normal": routed.output, "late": routed.late},
)


async def batches():
    yield cf.Watermark(base + timedelta(microseconds=1))
    yield pa.table(
        {
            "ts": [base, base + timedelta(microseconds=2)],
            "symbol": ["a", "a"],
            "seq": [0, 1],
            "x": [10.0, 20.0],
        },
        schema=schema,
    )
    yield cf.Watermark(base + timedelta(microseconds=2))


async def main():
    values = {"normal": [], "late": []}
    async with program.stream(
        {"events": batches()}, watermarks=cf.SourceProvidedWatermarks()
    ) as results:
        async for event in results:
            values[event.name].extend(event.table["x"].to_pylist())
    if values != {"normal": [20.0], "late": [10.0]}:
        raise RuntimeError(values)


asyncio.run(main())
```

The example uses `SourceProvidedWatermarks` and this trace, with times relative
to its UTC base: `W=1µs → [t=0,x=10; t=2,x=20] → W=2µs`.
With zero allowed lateness, it checks `late=[10.0]` and `normal=[20.0]`.
The explicit `RuntimeError` check remains active under Python optimization.
The async context owns the job and awaits its cleanup; with the default
checkpoint-off mode it creates no checkpoint storage.
This iterable example demonstrates routing; durable restart requires the
explicit bindings described below.
The formatted, standalone [26_late_side_output.py](../../examples/26_late_side_output.py)
includes the same checks and a 30-second deadline. Run it with
`uv run --no-sync python examples/26_late_side_output.py`, or add `-O` after
`python` to verify optimized execution.

The selected stage must be one current rolling or cross-section
`with_columns` or `filter` stage, with stateful operands referencing existing
columns of that stage's input. Row-local precomputation can create those
columns. Nested stateful operands, mixed rolling/cross-section families,
incompatible cross-section grouping, or an already-stateful input are rejected
with `ambiguous_late_stage`. Batch collection/compilation is unsupported.
The [Python reference](python-api.md#lateoutputs-and-local-late-policy) defines
the declaration and local-policy precedence.

### Closing coordinates and normal output

Let `t` be event time, `L` allowed lateness, and `W` the operator's current
input watermark. The closing coordinate `C` is `t + L` for rolling and
exact-time cross-section groups, or `bucket_end + L` for fixed-bucket
cross-section groups. A row arriving with `C <= W` is late; equality is late.
Without a watermark there is no watermark-based late classification.
Overflow and invalid time/identity values remain errors.

Normal output has the same calculation, schema, finality, and ordering as
`Drop` with the same settings. Late rows are excluded from normal state.
Side output does not retract results, reopen groups, or automatically feed
rows back into a calculation. It applies only to rolling/cross-section streams;
ASOF, fixed-window assignment dropping, session windows, null/duplicate
quarantine, and array/provider execution do not acquire a late side output.

### Diagnostic rows and control messages

The late table preserves every input field at the selected operator boundary,
including fields computed upstream, followed by the nine non-null fields below.
It contains the operator's input rows, rather than the original source schema
or the normal calculation's added output columns. The caller's `Batch` remains
unchanged. Input field names beginning with `_cf_late_` are reserved whenever
side output is enabled.

| Field                          | Arrow type | Meaning                                                     |
|--------------------------------|------------|-------------------------------------------------------------|
| `_cf_late_node`                | `string`   | Native state node ID                                        |
| `_cf_late_input_port`          | `string`   | `input`                                                     |
| `_cf_late_event_time_micros`   | `int64`    | Row event time in UTC microseconds                          |
| `_cf_late_closing_time_micros` | `int64`    | Closing coordinate `C`                                      |
| `_cf_late_watermark_micros`    | `int64`    | Watermark `W` used for classification                       |
| `_cf_late_reason`              | `string`   | `late_row`                                                  |
| `_cf_late_source`              | `string`   | Input envelope's metadata source                            |
| `_cf_late_sequence`            | `uint64`   | Input envelope's metadata sequence                          |
| `_cf_late_row_index`           | `uint64`   | Zero-based row offset across that envelope's record batches |

These fields describe an input occurrence at an operator boundary. They are
neither a global deduplication key nor a replay cursor. The late output
`Batch` has its own sequence, persisted independently in checkpoints;
`_cf_late_sequence` remains the input metadata sequence.

At source admission, `StreamingRunner` replaces the source-provided metadata
source and sequence with the physical source binding ID and the runtime's
per-source sequence. Diagnostics copy the metadata that reaches the selected
operator, so a directly connected source uses those runtime-assigned values.
The source's original `Batch` remains unchanged.

Raw late rows retain input occurrence order, including repeated late
occurrences. They are not sorted by event time. Neither `Watermark` nor
`Idle` propagates down this branch. FIFO `Barrier` and EOF still propagate,
and a branch with no late rows still participates in each checkpoint epoch.
There is no total arrival order across normal and late outputs.

A late branch can end at a Sink or pass through built-in single-input table
expressions or single-input SQL before a Sink. Temporal successors, Union,
multi-input merges, external operators, and array paths are rejected, including
after an allowed transform. Aggregate SQL such as `COUNT(*)` emits cumulative
snapshots as late batches arrive. Intermediate snapshots depend on chunk
boundaries and do not inherit the raw late port's row-level equivalence.
`late_rows` counts rows excluded from normal computation; observe Sink/edge
metrics for delivered rows.

### Logical names and physical bindings

| Surface                                          | Normal output   | Late output   |
|--------------------------------------------------|-----------------|---------------|
| Example Program and `StreamOutput.name`          | `normal`        | `late`        |
| That Program's compiled Sink bindings            | `normal.output` | `late.output` |
| Single native state node with both ports exposed | `output`        | `late`        |

The Program lowers to one state owner plus named expression exits. The
unconnected ports of those exits determine the qualified physical names.
A single native state node instead exposes two uniquely named ports.
Inspect the actual plan's `source_binding_ids` and `sink_binding_ids`;
additional topology can change qualification. Python logical aliases are
translated by `Program.stream` and are not serialized into exported projects.

For a graph-only plan, supply the physical bindings and a stable
`ManagedCheckpointRuntime` to `StreamingRunner`. For a connector-backed
project, complete its `sources`, `sinks`, and state configuration, compile
with `compile_stream_project`, and launch `StreamingRunner(plan)`.
That plan already owns its bindings; duplicate external Source/Sink,
checkpoint, or config arguments are rejected.

### Failure and resource boundaries

Input validation covers the whole envelope before emitting any late chunk
or installing accepted state, metrics, or sequence changes. A later invalid
row, accepted duplicate identity, oversized diagnostic row, or scratch-budget
failure rejects the envelope without leaking an earlier valid late row.

A send that fails or is cancelled after some chunks were delivered terminates
the job. Live callback retry is forbidden; recover from the last compatible
durable cut. Already delivered output cannot be rolled back by the operator,
and two sinks are not guaranteed to become visible simultaneously.

Each edge has logical row/envelope and byte budgets. Late planning also checks
its scratch row/byte budget and preflights every diagnostic row, including
appended fields, before sending. It materializes bounded chunks as it emits.
A batch that fits the source edge can still exceed the diagnostic or scratch
limit. One oversized diagnostic row fails with an `output_row_too_large`
operator error naming the row index, its required bytes, and `max_bytes`;
a scratch overrun reports the required `rows=`/`bytes=` against the configured
limits. These budgets do not cap all retained operator state, application-held
results, or process RSS.

Callback completion releases its owned input/plan references. Arrow backing
allocations can remain alive through queued outputs, downstream callbacks, or
sinks until the last shared reference is released. Falling charged-byte
counters therefore do not prove physical memory was reclaimed. Side output
adds classification, diagnostics, and delivery work; no throughput improvement
is implied.

### Durable recovery of both branches

Enabling a new policy or changing ports, schema, node identity, or topology
requires a new lineage. Choose and record the source position where the new
policy begins and a new stable state root. Keep historical replays in isolated
outputs, or explicitly choose and validate Sink deduplication. Never copy or
rename old `Drop`/`Error` checkpoints to impersonate compatible state;
previously discarded rows can only be obtained from retained source history.

Use a lossless replayable Source with real pause/report/seek evidence and
reproducible data, control, and watermark traces. Keep plan, source, Sink, and
state identities stable for every restart. A generated iterable counter cannot
stand in for this replay contract.

Bind an independent existing [file Sink](connectors/file.md) to each physical
output. Each has its own output directory and stable identity. Both participate
in aligned epochs, even when the late epoch is empty. A successful
`trigger_checkpoint_async()` identifies the durable cut from which a fresh
compatible plan and runner can resume. The call waits for manifest publication,
transactional sink commit, and durable source acknowledgement; a failure at any
of these stages does not return a successful epoch. Terminal recovery completes without
reopening ended sources or repeating final output. Restore is fail-closed
about the independent late sequence: a checkpoint missing a compatible
`late_output` version-1 object, or carrying one for a policy without side
output, fails with `CheckpointMismatch` (Python `CheckpointError`) instead of
inventing a sequence.

Verify the two output directories independently across the durable cut,
an empty late epoch, and terminal restart. Ordinary sinks can repeat writes
after recovery. Stronger delivery requires a proof for each output's complete
Source/operator/Sink route; inspect each requested/effective guarantee.
Transactional file sinks provide their own epoch protocol, not a distributed
transaction across two destinations. A `Program.stream` iterator, with or
without opt-in temporary checkpoints, does not provide persistent restart or
exactly-once application delivery.

### Run the file recovery example

The complete native
[late_output_recovery.rs](../../crates/calc-flow-connectors/examples/late_output_recovery.rs)
uses the public Rust `StreamSource` and existing `TransactionalParquetSink`.
Python's built-in file sinks are bound as part of a complete connector project;
that plan cannot accept a separate Python Source binding. This native example
supplies the replayable source and both file sinks explicitly, with no new API.
Its single rolling node exposes source `input` and sinks `output` and `late`.

From the repository root, these commands run three separate processes:

```bash
cargo run -p calc-flow-connectors --example late_output_recovery -- cut target/late-files-v1
cargo run -p calc-flow-connectors --example late_output_recovery -- resume target/late-files-v1
cargo run -p calc-flow-connectors --example late_output_recovery -- verify target/late-files-v1
```

Use a previously absent root; `cut` refuses an existing directory. It writes
the immutable `trace-v1.json` and starts this new SideOutput lineage at source
offset zero. That trace is `W=10 → [t=20] → W=30 → [t=6,t=40] → W=50`, in UTC
microseconds, with `x=t` and zero allowed lateness. The source pauses after the
first data envelope and reports next offset 2 in its cursor. A completed
checkpoint commits epoch 1 in both `outputs/normal` and `outputs/late`;
both manifests have zero rows because `t=20` is still buffered. The job is
then cancelled and its tasks and queue credits settle.

`resume` constructs fresh source, plan, sinks, and managed state at that same
root. It checks that the source opens at offset 2. Separate Parquet reads check
normal `(ts,seq)=[(20,0),(40,11)]` and late `[(6,10)]`. The normal lag of `x`
is null at 20 and 20 at 40, proving the pre-cut state survives; the late row's
diagnostics contain source `input`, sequence 1, and row index 0. Although the
source constructs batches with metadata source `trace-v1`, runtime admission
replaces it with the physical binding ID `input` before the rolling node sees
the envelope.
`verify` starts another runner against the terminal checkpoint, checks
`Source.open=0` and the unchanged terminal epoch, and compares committed file
names and bytes in each output directory before and after restart. Each route's
requested and effective delivery is checked separately as exactly once.

Keep the trace, plan and policy, state root, and both output identities stable
between commands. A changed trace is rejected; a changed policy needs a new
root and an explicit activation position. These commands retain their dedicated
root for inspection. Once finished, remove only that demo directory with
`rm -r target/late-files-v1` in Bash or
`Remove-Item -Recurse target/late-files-v1` in PowerShell. Running the example
without arguments performs all three phases in a temporary root and removes
it on exit; only the explicit-root commands demonstrate process restarts.

## Materialized Arrow inputs

Replay an already materialized table through the same public stream entry:

```python
data = pa.table({"value": [1, 2, 3]})
source = cf.table_input("events", schema=data.schema)
output = source.select(doubled=source["value"] * 2)


async def replay():
    config = cf.StreamRuntimeConfig(edge_budget=cf.EdgeBudget(2, 1024))
    async with output.stream(data, config=config) as results:
        return pa.concat_tables([table async for table in results])
```

A non-empty list or tuple of Table, RecordBatch and table Batch values is also
accepted for one dynamic input. The sequence is schema-checked and concatenated
into one materialized input whose chunks reuse the caller's immutable buffers;
it then uses the same native source, so no Python source call happens per batch.
The stream call captures list and tuple items immediately, so later changes
to the caller's list do not change that stream. For custom sequences, see
[when the stream reads inputs](python-api.md#streaming-results).
Each supplied RecordBatch, including an empty one, remains a source record
boundary. Tables use their Arrow-exported record boundaries. Zero-column
inputs preserve their row counts.
Empty sequences, mismatched schemas and non-Arrow items are rejected.

`Program.stream({"events": data})` also accepts Table, RecordBatch and table
Batch values. One Arrow import shares immutable buffers; the native source
emits record slices that fit both row and visible-byte limits, without Python
source calls per batch. A single row that cannot fit fails the job. Empty inputs
retain their schema. Record boundaries can produce smaller batches; chunking
affects per-batch outputs such as cumulative SQL snapshots. When every dynamic
input uses the native Arrow source, the result queue is also native, so
result delivery does not call a Python sink per batch. Iterable and mixed inputs
retain the ordinary Python result bridge with the same bounded backpressure.

At a snapshot SQL ingress, supply one Table, RecordBatch or table Batch
per materialized input. The iterable adapter delivers the whole relation
within the budget. Sequences and explicit sliced Arrow bindings are rejected
there. See [snapshot SQL](#complete-replacement-snapshot-sql).

Default event-time ordering checks and generated watermarks match iterable
inputs. An explicit bounded-disorder or disabled policy replaces those checks.
These ordinary materialized inputs cannot emit source-provided watermarks.
For complete timestamps see [the dedicated binding](#cross-section-execution-choices).
Reader and generic C stream providers require separate lifecycle handling and
are not accepted.

For explicit runners use `cf.SourceBinding.from_arrow(data, budget=...,
watermark_policy=...)`. Its default is disabled watermarks, and the supplied
budget must fit the runner's edge budget. The binding preserves imported Arrow
schema and Batch metadata; convenience expression streams apply the same schema
normalization as iterables. A binding retains its imported buffers for reuse;
each job releases its own references on EOF, cancellation or failure. Keep the
binding only as long as reuse is needed. Slices can pin larger backing buffers:
edge budgets bound queued logical slices, not the materialized input or RSS.
Closing a convenience result also releases its captured input references and
discards queued outputs; the closed result can still expose native job status.
The cursor offers no persistent replay or exactly-once delivery guarantee.

## Stream ownership and SQL boundaries

`stream(inputs, /, *, runtime=None, options=None, config=None, watermarks=None)`
constructs a one-shot `StreamResults` owner. `Program.stream` also accepts
`portability=`. A single-table declaration with no static parameters
accepts one async iterable, materialized Arrow input, or `SourceBinding` directly; multiple or static
inputs require a logical-name mapping. `Program.stream` always takes a mapping.
Input and watermark-policy mappings are copied immediately, but source references
and read-only Arrow buffers are shared. Opening sources, compiling the fresh plan,
and starting the native job happen on context entry.

Iteration requires an entered context and one consumer. After a `break`
from `async for`, leave the `async with` block or call `await results.aclose()`
to stop the job and release its sources. A `break` alone leaves the result
owner open. Cancelling a pending read also triggers cleanup. `aclose` is
idempotent.
Native failure raises `StreamingRuntimeError`; it is not reported as successful
empty output. After entry, `results.job` provides status and job controls while
the context retains ownership.

Native row/byte edge limits and a bounded result queue apply backpressure to
slow consumers. `StreamRuntimeConfig.edge_budget` also bounds each iterable
input batch; schema mismatches and oversized batches fail with the input name.
This does not bound tables that application code accumulates after reading them.

An append streaming SQL stage supports one alias or the shared
[exact-schema UNION ALL subset](relational-frontends.md#same-schema-union).
DataFusion `ASOF JOIN … MATCH_CONDITION` is available in batch SQL. Streaming
SQL and `snapshot_sql` reject that syntax during planning. SQL `ASOF_JOIN(...)`
and Python `asof_join(...)` use the [stateful ASOF operator](asof-join-guide.md)
for matches across batches.
Union preserves each ingress FIFO and duplicates; compare all output rows at
all-source EOF without a cross-source ordering promise. Ordinary aggregates
and `GROUP BY` emit a full cumulative result after each batch by default.
For example, `SELECT SUM(value) AS total FROM input` emits `1` after `[1]` and
`6` after `[2, 3]`; grouped snapshots include every current group, including
unchanged ones. Eligible aggregate queries use native incremental accumulators
and update them with only the new input rows, without retaining historical
input batches. For example, the plain grouped Int64 `SUM(delta)` in
[stock account positions](#stock-account-positions) follows this path.
Full snapshots still materialize all current groups. Queries outside the
supported native shapes retain input and rerun over it; their memory,
checkpoint size, and query cost can grow with stream length. State is
checkpointed when checkpointing is enabled. There is no fixed SQL state cap
by default. Supply
`StreamRuntimeConfig(sql_state_budget=StateBudget(20_000_000, 8 << 30))`
to enforce application limits. The budget's cumulative input row/byte
accounting also applies when native compact state is selected.

The compact path for one grouped integer `SUM` uses partitioned native state.
Routing preserves input order in slices of up to 4,096 rows. A managed job
with at least two pool workers can process a record batch of 131,072 or more
rows in chunks of up to 262,144 rows when the query has no `WHERE` predicate
and the group keys and sum argument use only fixed-width input columns.
Each large chunk must fit the execution memory budget. With insufficient
workspace the operator keeps the 4,096-row chunks.

Updates can run in parallel across native state partitions when there are
multiple partitions, at least two pool workers and at least 131,072 rows in
the current chunk. Smaller chunks, including a short final chunk, update
serially. These decisions are independent of DataFusion query partitions.
The [grouped SUM tests](../../crates/calc-flow/src/operator/sql/keyed_sum_tests.rs)
cover parallel admission and workspace limits.

The general compact aggregate stores `Int64` state and result columns as
nullable signed integers. Snapshot output and the managed checkpoint worker
read these columns directly into Arrow arrays. For general grouped aggregates
with only numeric and Boolean state and result columns, incremental checkpoint
accounting reads the selected key sizes without copying the group indices.
Budget accounting still charges the conservative `ScalarValue` width.
Group order and the checkpoint format remain unchanged.

Direct Rust calls to `SqlOperator::prepare_checkpoint_async` read compact
keyed SQL groups directly into Arrow columns. Each step copies at most
128 values or 64 KiB of string payload and releases the state lock before
yielding. Full and incremental checkpoints use the same column order and
wire format as synchronous capture. Completed Arrow batches, selected group
indices and IPC encoding still require memory. Managed jobs prepare
initialized SQL aggregates on their checkpoint worker using the synchronous
export path.

Use `StreamRuntimeConfig(sql_compact_state_budget=StateBudget(100_000, 64 << 20))`
to limit each aggregate SQL node to 100,000 live groups and 64 MiB of conservative
owned-state charges. `StateBudget.max_rows` means live groups here, including
null-only groups, rather than cumulative input rows. Charges include plans,
encoded keys, owned key/value/ordering scalars, container capacity, cached
results, dirty tracking, checkpoint metadata and cached checkpoint/log segments.
The installed state and transaction or restore candidate pay simultaneously;
held captures remain charged until released. A candidate or checkpoint can
therefore exceed the budget even when the installed winners alone fit. Failed
candidates release their leases without installing new state.

Input/output buffers, expression workspaces, physical-proof headroom, decoded
validation buffers and serialization scratch use separate engine reservations.
An IPC buffer's ownership lease pays its engine reservation once. The compact
budget limits owned state, not serialization peak memory or process RSS.
There is no fixed RSS guarantee even for a fixed key set.

An explicit compact budget requires supported compact execution at every
aggregate SQL node; row-local SQL is unaffected. Registered UDFs and unsupported
aggregate shapes, types or execution models are rejected. A declared schema
allows admission checks during preflight; otherwise checks occur before the
first nonempty input can commit or emit. The ordered physical proof below still
needs nonempty input. Unsupported admission reports an invalid
`sql_compact_state_budget`; exceeding a group/byte limit is a state-budget
failure. Convenience streams surface native job failures as
`StreamingRuntimeError`; errors do not cause a switch to retained history after
compact state has been installed. Both SQL budgets default to `None`; when
configured together, the cumulative input quota and compact-state limits both
apply. Neither changes the semantic plan fingerprint.

For retained SQL input, a small projected slice can keep much larger Arrow
buffers live. When the backing bytes exceed both four times the visible size
and 64 KiB, the operator detaches the projected records. Primitive columns
copy their visible values and validity bits directly. Their reservation
covers the visible data and array headers for every column in every batch,
including zero-row batches. Mixed layouts with non-primitive fields still
use IPC. Both paths reserve workspace before copying, and checkpoints keep
the same IPC format.

When a single primitive column contains overlapping slices from one
allocation, the detached batches can share a new value buffer. The visible
ranges must form a continuous prefix from the first slice as batches arrive,
and their union must fit in half the total row count. Each batch keeps its
own validity bits. The original parent is released by the detached data.

Other SQL remains batch-local. In default mode, `ORDER BY` and `LIMIT` apply to
each snapshot; SQL window functions alone remain batch-local. Downstream stages
receive each snapshot as new rows. Batch SQL accepts multiple aliases.
Multi-alias append SQL in a stream follows the
[same-schema union subset](relational-frontends.md#same-schema-union).
[`cf.snapshot_sql`](#complete-replacement-snapshot-sql) replaces complete
relations in streams. Use native `ts`
operations for rolling state and the documented window/join declarations for
event-time aggregation and matching.

SQL results have a new row lineage and no inherited temporal ordering. The
supported pipeline above calculates rolling values before SQL, then may apply
row-local expressions after it. A deterministic single-input row-local SQL
stage can feed a fixed UTC event window when it passes through or purely
renames the time column. See [fixed UTC event windows](relational-frontends.md#fixed-utc-event-windows)
and [SQL composition](expressions.md#sql-composition).
Program stream outputs are table expressions.

By default, `TableExpr.stream`, `Program.stream`, and streaming
`Program.execute` run with checkpointing off and ordinary output sinks. A
`StreamRuntimeConfig` that leaves `checkpointing` unset (`None`) keeps that
default. These jobs create no checkpoint storage and skip snapshots (including
at EOF) and recovery-only journals. Because no checkpoint runtime is present,
admission does not require operators to prove a checkpoint lifecycle. State
needed for computation, watermarks, edge/state budgets, output delivery, and
awaited cleanup still apply.

Pass `options=cf.RunOptions(stream=cf.StreamRuntimeConfig(checkpointing=True))`
to run a convenience stream with a temporary managed checkpoint root. Passing
the runtime config through `config=` has the same effect. The checkpointed
admission rules then apply. The root is removed after native cleanup finishes.
See [checkpoint modes](#checkpoints-and-recovery).

Async iterable inputs provide best-effort delivery and no replay; a generated
counter is not a recoverable source cursor. Even a supplied replayable
`SourceBinding` does not make the convenience output iterator durable, with or
without temporary checkpoints, or provide exactly-once application delivery.
Use explicit sinks and a stable checkpoint root for those guarantees. Arrow
results omit the `Batch` envelope; use an explicit sink when application
processing needs its metadata or delivery acknowledgement.

### Migrate a checked Int64 absolute-value callback

If a Python scalar UDF only applies `pyarrow.compute.abs_checked` to a
nullable Arrow `int64` column, replace the call with a built-in SQL expression
such as `SELECT abs(amount) AS magnitude FROM input` in `TableExpr.sql`.
Preserve the output alias and any columns that downstream stages use. Remove
the migrated call's UDF reference and drop its registration once every call
site has migrated. Keep explicit registration for callbacks with custom
behavior.

`TableExpr.stream` runs this projection on each input batch in the native
DataFusion job without registering a Python scalar UDF. For `int64`, `abs`
preserves the type and nulls. The minimum value (`-9223372036854775808`)
overflows and fails the stream with `StreamingRuntimeError`, matching the
checked failure of PyArrow. The migration example is scoped to `int64`.

Run the native path of [example 03](../../examples/03_registered_udf.py) to check
`magnitude=[100, None, 0, 250]` across two Arrow batches.

```bash
uv run --no-sync python examples/03_registered_udf.py --native
```

### Changelog aggregate output

`cf.sql` and `TableExpr.sql` retain the default full-snapshot behavior.
`cf.changelog_sql(query, /, **tables)` and `TableExpr.changelog_sql(query, /)`
opt a stream aggregate into changelog output. Rust selects it with
`SqlOperator::set_aggregate_output_mode(SqlAggregateOutputMode::Changelog)`
before state admission. Project-v3 SQL nodes express the same choice as
`aggregate_output="changelog"`; omitted or `"snapshot"` retains snapshots.

Changelog is compact-only and limited to one stream input alias. Batch,
non-aggregate, multi-alias, latest-relation, UDF, and other shapes without
compact support are rejected rather than rerun over retained history. Outer
`ORDER BY` and `LIMIT` are unsupported. Every `GROUP BY` expression must occur
exactly once in the final projection as the same typed expression or an alias,
without a cast, so the visible row carries its group identity. A global
aggregate uses the singleton empty group key.

The output schema is the ordinary projected SQL schema followed by a non-null
Utf8 `_cf_op` field; a user output field named `_cf_op` is rejected. Its only
values are `"retract"` and `"upsert"`. Both carry the complete projected row,
and a retract carries the previously visible values rather than just keys.
Internal group IDs and canonical key bytes are not exposed.

For each accepted data batch, the operator compares the previously emitted
visible relation with the updated one. A newly visible group emits only an
upsert. A changed visible group emits a retract with its old row followed by an
upsert with its new row. A group leaving `HAVING` emits only a retract; entering
`HAVING` emits only an upsert; remaining hidden or producing an identical
visible row emits no operation. A completely unchanged relation therefore
produces an empty changelog, not a snapshot. Comparison includes nulls and
exact typed values; Float32/Float64 equality uses exact bit patterns, so
signed-zero and NaN-payload changes are visible.

Changes are ordered by ascending internal group ID, with retract before upsert
within one group. One accepted data Batch flushes its ordered changes at the
same boundary where default mode emits a snapshot. Edge-budget chunking can
split only between operations and never reorders a retract/upsert pair.
Watermark, idle, and EOF add no synthetic baseline or extra diff.

Restored committed aggregate state is the next diff baseline. Restore emits no
bootstrap upserts. Changelog does not add consumer deduplication or an
exactly-once guarantee; durable replay follows the existing per-output delivery
contract, and ordinary sinks may observe repeated operations.

### Compact ordered LAST_VALUE

The ordered MVP admits one built-in `LAST_VALUE(value ORDER BY ...)` over a
single plain input scan with a nonempty, direct-column `GROUP BY`. Group keys
may be signed/unsigned integers, Boolean or Utf8/LargeUtf8, including composite
and null keys. The value must be a direct integer, Float32 or Float64 column;
each ordering term must be a direct integer or Timestamp column. Timestamp
units `s`, `ms`, `us`, `ns` and timezone information are preserved. Projection
may select/alias group keys and the aggregate result, with an optional final
full-result sort.

Filters inside this SQL node, HAVING, LIMIT, DISTINCT, mixed/global/window
aggregates, expression operands/orderings, other types, joins and subqueries
are outside this ordered compact shape. Without an explicit compact budget,
they use retained execution where the underlying SQL supports them. This does
not extend compact support to every ordered aggregate or to session windows.

Admission also certifies the default DataFusion 56 session/options and standard
rules, an unbounded DataFusion memory pool, one FIFO input partition with no
advertised ordering, and exactly one native `Single` grouped accumulator with no group clustering.
Alternate/custom engine pools or execution models fall back to retained
execution without an explicit compact requirement. The independent compact
budget can still bound owned state with that default engine pool. An empty
first batch defers the ordered physical decision until nonempty input arrives.
After compact admission the mode is fixed; later failures cannot recover
discarded input by changing modes.

Each group owns a nullable winner, its entire ordering tuple and an `is_set`
flag, without owning historical input arrays. Comparison follows the resolved
SQL sort options lexicographically. `ORDER BY t` resolves to `ASC NULLS LAST`;
`ORDER BY t DESC` resolves to `DESC NULLS FIRST`.
Explicit `ASC`/`DESC` and `NULLS FIRST`/`NULLS LAST` apply independently to every
term. `LAST_VALUE` selects the last tuple in that ordering, so descending order
can select the smallest non-null timestamp. Null ordering keys participate in
comparison. Default and explicit `RESPECT NULLS` permit a null winning value;
`IGNORE NULLS` skips null values, while retaining null-only groups with a null
result and an unset flag. NaN is a value, not SQL null.

Equal complete tuples preserve the first encountered winner within/across
batches and compatible recovery. If the business rule requires a sequence
tie-breaker, explicitly write it in SQL, for example
`LAST_VALUE(price ORDER BY timestamp ASC NULLS LAST, sequence ASC NULLS LAST)`.
No hidden sequence is added. Complete cumulative results still require
O(keys) output materialization and have no extra group-order guarantee; request
an outer `ORDER BY` when result order matters.

Existing Rust debug tracing reports retained fallback with `node`, `mode` and
`reason`. Explicit operator checkpoints expose `state_layout`: ordered compact
state uses layout 5 and has no `input-retained` segment. Its `rows` metadata
continues to count cumulative accepted input, not live groups.

### SQL aggregate recovery compatibility

`Runtime().capabilities()` lists SQL `state_version=2` and layouts `3`, `4`,
`5`, and `6`. Append aggregates use layout `3` for ordinary compact state,
`4` for retained input, and `5` for ordered compact state.
[Restricted replacement aggregates](#restricted-replacement-aggregates) use
layout `6`. The operator's semantic state version is separate from
the checkpoint layout and its native accumulator semantics. Compact control
records use `native_semantics=1` for layout 3 and `native_semantics=2` for
layout 5; retained layout 4 has no native accumulator semantics field.
These are stream checkpoints; the inventory does not provide batch query
resume. Layout numbers belong to each operator: rolling layouts 5/6 are
independent of SQL's formats.

For full and delta compact captures, the Arrow IPC writer can preallocate
a smaller output buffer for large primitive columns. It estimates the
file size from visible rows, column widths and metadata. Small files,
variable-width schemas and estimates that cross the usual capacity boundary
keep incremental growth. The runtime charges capacity before allocation
and retains the charge with the segment. For schema digests the writer
streams the file bytes directly into SHA-256. The file format and
checkpoint identity are unchanged.

Compatible layout-3 compact and layout-4 retained checkpoints remain supported.
A nonempty retained checkpoint resumes retained execution even if its query
would compact in a fresh job. An explicit compact budget rejects that restore;
switching requires a new lineage/state root and replayable input, rather than
discarding history during restore.

For a managed Runner, an append snapshot with one direct non-null Int64 key
and one direct nullable Int64 `SUM` operand can persist layout-3 state as native
v4 pages. The admitted query projects the key and sum and has no filter,
ordering, or computed operand. Unchanged group bases and log frames keep
their previous object handles. The existing group-log compaction policy
still governs when the base changes. Compatible opaque layout-3 checkpoints
resume and publish a complete inventory on the first native cut. A rollback
to a reader that predates SQL native pages uses a verified opaque backup.

Ordered compact checkpoints use layout 5, including full/delta captures. Their
identity binds query/aliases, schemas, resolved ordering columns/options,
Timestamp units/timezones, null treatment, tie/grouped execution model and
engine versions. Unknown versions, incompatible identities and corrupt state
fail closed, including checksum-valid impossible winner/flag combinations.
Restore rebuilds group and byte charges from actual state under the current
budgets; a tighter budget may reject an otherwise compatible checkpoint.
Failed restores preserve the previously installed state. Checkpoint format
compatibility alone does not supply replay or exactly-once delivery: those
also depend on the source/sink route described in
[checkpoints and recovery](#checkpoints-and-recovery).

## Explicit connectors and recovery

Build expressions with `cf.table_input`, Python operators, and `cf.Program`.
Declare the input schema before sources start. For rolling and cross-section
work, declare entity/event-time/sequence keys and a non-null
`timestamp[us, UTC]` event-time field. Call `program.compile_stream(runtime)`
(or omit runtime when no custom registration is needed), then pass that plan,
sources, sinks, and `ManagedCheckpointRuntime` to `StreamingRunner`.

[Example 10](../../examples/10_symbolic_streaming_recovery.py) is a complete
expression-based rolling job: it builds a program, binds `"input"` and
`"output"`, checkpoints during processing, and resumes with both state stages
restored. See [expression workflows](workflows.md#run-continuously-and-recover).

Bind the plan's `source_binding_ids`, `static_input_ids`, and `sink_binding_ids`.
These are physical graph names. Direct `StreamingRunner` bindings use them;
`TableExpr.stream` and `Program.stream` translate logical input/output names. Each stream compile creates a fresh owning native
plan, and each runner starts once. Convenience batch collection never starts a
job or chooses checkpoint storage.

The explicit graph alternative is demonstrated by
[`04_continuous_runtime.py`](../../examples/04_continuous_runtime.py):

```python
plan = (
    PipelineBuilder("orders")
    .expression("calculate", "result = value + 1")
    .compile_stream()
)
runner = StreamingRunner(
    plan,
    {"input": SourceBinding(source, watermark_policy=DisabledWatermarks())},
    {"output": [SinkBinding.ordinary("archive", sink)]},
    ManagedCheckpointRuntime(".calc-flow-state/orders"),
)
job = runner.start()
print(job.status())
outcome = job.wait()
```

For an asyncio application, await `runner.start_async()` and
`job.wait_async()`. Source and sink callbacks are async in both cases.

Both expression and builder stream compilation produce graph-only plans for
connectors owned by the application. A connector-backed project uses
`compile_stream_project(project)` and then `StreamingRunner(plan)`; the
compiled project already owns its registered source/sink factories, state root,
and runtime settings.

## Source contract

Native Python coroutine callbacks are classified once when submitted to the
job's event loop, avoiding repeated general awaitable inspection per batch.
Custom awaitables and configured task factories retain their asyncio scheduling
policy. Batches, source polling, sink backpressure and awaited cancellation
cleanup retain the same boundaries.

A Python source implements:

```python
class Source:
    def capabilities(self) -> SourceCapabilities: ...
    async def open(self, cursor: Cursor | None) -> None: ...
    async def next(self) -> Data | Watermark | Idle | None: ...
    async def close(self) -> None: ...
```

The runtime samples `capabilities()` once during preflight, before `open()`.
Keep it deterministic and free of I/O. It declares:

- whether an exact accepted position can be paused, reported, and sought;
- whether accepted data can be lost before runtime observation;
- strict maximum rows and bytes for one batch;
- exact or unknown Arrow schema evidence;
- whether the connector emits native watermarks.

A `Data` event pairs an immutable `Batch` with a `Cursor`. The cursor must name
the next unread position after that batch, not its starting position. Cursor
order bytes must advance monotonically, while the bounded JSON payload contains
only the connector position needed for replay. The runtime assigns the stable
source ID to an unbound cursor during admission.

Return `None` only for permanent end-of-input. Use `Idle()` when no data is
currently available but the source remains live. `close()` must be safe after
normal completion, launch failure, cancellation, or another connector's error.

Rust uses the same lifecycle through the `StreamSource` trait. See
[`04_continuous_runtime.rs`](../../crates/calc-flow/examples/04_continuous_runtime.rs).

## Watermark policies

`stream(..., watermarks=None)` chooses a policy for each ordinary iterable input.
If the declaration has `event_time`, arriving timestamps must be non-null and
nondecreasing across every row and batch of that logical source. This ordering
applies across all entities, not separately per symbol. A decrease rejects the
batch with its input name before admission; the adapter never sorts or drops rows.

The default uses native `BoundedOutOfOrderness` with a one-microsecond delay,
a zero emission interval, and no idle timeout. Its watermark is
`max_seen - 1 microsecond`. The zero interval arms no watermark timer: the
runtime publishes the watermark behind each data batch that advances the
observed maximum, in order on that source edge. Rows at the latest timestamp
remain open, allowing equal timestamps to span batches and entities. A larger
timestamp closes earlier ones as soon as its batch is admitted, without waiting
for the next iterable read; backpressure and scheduling can still delay
delivery. Empty batches and batches that do not raise the maximum do not
advance progress. Waiting at one timestamp alone cannot prove it complete.

Without declared event time, ordinary inputs use `DisabledWatermarks`.
Stateless expression and SQL stages still produce results as batches arrive.
Explicitly disabling watermarks on a temporal calculation leaves finalization
dependent on EOF or other progress provided by its graph when that operator
permits disabled watermarks. ASOF requires watermark progress from every
reachable source and rejects a disabled policy during preflight.

Pass one existing `WatermarkPolicy` to `watermarks` for a single dynamic input,
or a mapping keyed by logical dynamic input names for several sources. Static
parameters do not count as dynamic inputs. Omitted mapping entries select the
default. Unknown or static names and invalid policy values fail before source
opening. A supplied `SourceBinding` already owns its policy and cannot be
overridden through this keyword.

The available policies are:

| Policy                     | Use when                                                   |
|----------------------------|------------------------------------------------------------|
| `SourceProvidedWatermarks` | The transport emits trustworthy timezone-aware watermarks  |
| `BoundedOutOfOrderness`    | Calc Flow should derive progress from an event-time column |
| `DisabledWatermarks`       | The graph is stateless or windows should close only at end |

Bounded out-of-orderness names the event-time column, maximum delay, emission
interval, and optional idle timeout. The delay and any idle timeout must be
positive. A positive emission interval publishes generated watermarks on a
phase-anchored runtime timer. A zero interval arms no watermark timer and
publishes behind every data batch that advances the observed maximum, as the
default does. An explicit
`BoundedOutOfOrderness` permits disorder without the default monotonic-arrival
validation and publishes the native inclusive cutoff `max_seen - delay`.
Unmarked convenience rolling/cross-section stages use zero allowed lateness and
the error policy: rows whose native closing coordinate is at or before the
published watermark fail. A stage declared with `with_late_output` uses its
local side-output policy and allowed lateness. Window and join operators retain
their separately documented late-data rules.

With `watermarks=SourceProvidedWatermarks()`, an iterable may yield existing
timezone-aware `Watermark` objects between Arrow batches. These events use the
source-provided native capability and do not advance data cursors. The source
must justify completeness; native validation rejects regressing watermarks.
Generated and disabled policies reject manually yielded watermarks. An explicit
policy takes responsibility for progress instead of the default order check.

The progress driver computes the job
watermark from active ingresses. Idle and ended sources stop holding back the
minimum; data or a legal watermark reactivates an idle source. A quiet source
is not automatically made idle by the default. For a node combining inputs,
finalization follows that node's aggregate ingress progress; independent output
branches are not synchronized. Selecting an idle timeout can permit progress
past a quiet source, whose later rows remain subject to native late-data rules.
ASOF has its own stricter frontier: idle inputs retain their watermark and keep
holding back finality, and the ASOF output never becomes idle before both inputs
end. See [ASOF progress](asof-join-guide.md#watermarks-idle-and-late-input).

Watermarks are monotone progress declarations, not filters. The progress
driver forwards data unchanged. A window operator applies its own late rule:
an assignment is late when its window end is less than or equal to the current
input watermark.

### Session watermarks

`TableExpr.session` and `Program.session` accept the same `watermarks`
argument and map each policy onto caller-driven progress. Generated watermarks
advance after every push instead of on an emission interval, and sessions have
no idle timers.

| Policy                                           | Session progress                                       |
|--------------------------------------------------|--------------------------------------------------------|
| Default, with declared `event_time`              | Ordered: `max_seen - 1 microsecond` after each push    |
| Default without event time, `DisabledWatermarks` | No watermark; stateful results finalize at `finish()`  |
| `SourceProvidedWatermarks`                       | Only `push(..., watermark=...)` and `advance(...)`     |
| `BoundedOutOfOrderness`                          | `max_seen - delay` after each push; interval ignored   |

A policy with a non-`None` `idle_timeout` is rejected when the session is
created.

The ordered default validates arrival order like the stream default:
timestamps must be non-null and nondecreasing across every row and push of the
input. It also rejects a push whose rows are at or before the current
watermark, compared at the microsecond precision that operators observe. Such
a row would be late under the default rolling policy and fail the session;
rejecting it first raises `ConfigError` and keeps the session usable. The
latest timestamp stays open until a later push, an explicit watermark,
`advance`, or `finish()` closes it.

An explicit watermark declares the input complete up to that time. Under the
ordered default and `BoundedOutOfOrderness`, the effective watermark is the
maximum of the generated candidate and the explicit value. An explicit
watermark can therefore close the latest timestamp in the same call, and a
later generated candidate cannot move progress backward. After
`push(..., watermark=T)` under the ordered default, a row at `T` is rejected
and a row after `T` is accepted. A regressing explicit watermark is rejected,
an equal one adds nothing, and a disabled policy rejects every explicit
watermark. Combining generated and explicit progress is specific to sessions;
a stream source uses exactly one policy.

Under `SourceProvidedWatermarks` and `BoundedOutOfOrderness`, a session does
not check arrival order. Late rows reach the operators and follow their late
policies; an error policy fails the session. Rows dropped by
`late_policy="drop"` are not observable, because sessions expose no status or
late-row metrics.

## Event-time windows

Fixed UTC windows also support finite batch execution and the explicit
`CF_TUMBLE` / `CF_HOP` SQL dialect. See
[the shared window contract](relational-frontends.md#fixed-utc-event-windows).

Python expressions imported from `calc_flow` declare the same native operator with
`window.tumbling` or `window.hopping` and an ordered sequence of
`window.count`, `window.sum`, `window.min`, `window.max`, or `window.avg`
aggregates. Run
[`36_symbolic_event_window.py`](../../examples/36_symbolic_event_window.py) for a
grouped minute summary with explicit source watermarks. The
[symbolic window reference](expressions.md#symbolic-event-time-window-aggregation)
defines exact types, row origins, and the supported stateless transformations
before and after the window.

The [Rust runtime reference](../rust-api.md) covers native window extension work.

Runtime extension authors can create a `WindowSpec` and add a
`WindowAggregateOperator` to the graph:

```rust
let spec = WindowSpec::tumbling("event_time", Duration::from_secs(60))?
    .group_by(["account"])?
    .aggregate(AggregateFunction::Sum, "amount", "total")?;
let window = WindowAggregateOperator::new("minute_totals", input_schema, spec)?;
let plan = PipelineBuilder::new("orders")?
    .add_node("minute_totals", window)?
    .compile_stream(&udfs, &StreamRequirements::default())?;
```

The window operator has no default state budget below the JSON counter range
(9,007,199,254,740,991 rows and logical bytes). A window group stops counting
once its close is emitted, with checkpointing enabled or disabled, so the
budget bounds open window groups regardless of the checkpoint interval. The
logical row count is the number of open `(window bounds, group)` pairs; byte
accounting covers retained accumulator and key storage. Input and close
budget failures install no partial state. Rust callers can adjust the budget
with `WindowAggregateOperator::set_state_budget` before graph compilation;
recovery rejects a snapshot that exceeds the selected budget. The budget does
not include checkpoint segment copies or process RSS.

Run the complete source-watermark-window-sink example with:

```bash
cargo run -p calc-flow --example windowed_streaming
```

Project v3 represents the operator as a data-only `window` node. Python can
use that form directly; the functional Python builder has no separate window
convenience method. The
[project guide](projects.md#union-and-event-time-windows) contains the
exact project fragment.

Tumbling and hopping windows use fixed UTC microsecond geometry. Supported
aggregates are `count`, `sum`, `min`, `max`, and `avg` over the validated type
matrix. Output is deterministic by window bounds and group key. Empty windows
are not materialized. Null-time rows are dropped. Watermark equality with the
window end closes the window, and end-of-input flushes remaining state.
Hopping drops only already-closed assignments from a late row. No early,
update, or retraction output is emitted.

All declarations retain per-window accumulators and use physical snapshot
layouts 1 and 2, with bit-identical continuation after compatible restore. See
[window state and storage](runtime-envelope.md#window-state-and-storage) for
exact extrema, retirement, atomic rejection, and checkpoint details.

### Opt in to Window key sharding

An explicit runner can opt in to four-way Window key sharding. The graph
must connect one source to a tumbling Window with one
Utf8 group key and one Float64 SUM, then to one ordinary sink. The source may
use the identity projection inserted by symbolic lowering. An exact column
projection may sit between the Window and the sink.

```python
runner = cf.StreamingRunner(
    plan,
    sources,
    sinks,
    config=cf.StreamRuntimeConfig(checkpointing=False),
    window_key_sharding=True,
)
```

Rust callers add `.with_window_key_sharding()?` to their runner. The runner
uses a dedicated pool of four
native workers when it has the CPU and memory capacity and receives a single
Arrow record batch of at least 262,144 rows. The keys must be null-free and
every complete 512-row key block must match the first. Every lane must receive
data, and the busiest lane may own up to half the rows. The first nonempty
batch that cannot use this path selects serial execution for the rest of the
job. The Window orders closed rows by start, end, and encoded group key and
assigns one output sequence for the job.

Managed runners can use the same option with configured checkpoint storage.
Each sharded cut writes the Window's live rows in the existing checkpoint
format. When live state would exceed the sharded encoder's worker limit, the
runner switches to serial execution and keeps the pending checkpoint changes.
A switch with no live windows clears the prior snapshot inventory. An existing
checkpoint that exceeds the sharded restore workspace is restored through the
serial path. The setting does not change the project document.

## Sink contract

An ordinary sink implements async `open`, `write`, and `close`. It can provide
at-least-once delivery on a lossless replayable route, but recovery may call
`write` again for data beyond the last durable checkpoint.

Transactional and epoch-idempotent sinks additionally implement:

```text
begin_epoch -> write* -> pre_commit -> commit
                             └──────> abort (before durable manifest)
recover (after restart) -> finish the manifest-recorded decision
```

`pre_commit` returns bounded JSON evidence; it must not contain secret or row
payloads. `commit` must complete the exact prepared epoch. `recover` must make
the recorded decision idempotent. Choose `SinkBinding.transactional` or
`SinkBinding.epoch_idempotent` only when the connector actually implements
that protocol.

## Delivery requirements

These controls apply to explicit stream plans and sinks. The convenience
iterator runs without durable state and does not provide durable application
delivery.
Declare requirements during stream compilation:

```python
requirements = StreamRequirements({"output": DeliveryGuarantee.EXACTLY_ONCE})
plan = builder.compile_stream(requirements=requirements)
```

Omitted outputs request at-least-once. Exactly-once requires lossless exact
replay from every reachable source, deterministic restore for every stateful
operator, and transactional or qualifying epoch-idempotent evidence from every
bound sink. The entire route is checked before connector `open()`.

`job.status()["delivery"]` reports requested and effective guarantees per
output. Treat that status as the runtime proof for the compiled route, not as a
substitute for configuring the external system correctly.

## External provider lifecycles

Rust external stream operators must report a public `StreamOperatorLifecycle`
proof. The default is `Unproven`. When a trusted `StreamOperatorFactory`
creates a stateless operator, `compile_stream` requires
`microbatch_invariant: true`; if any output requests exactly-once delivery,
compilation also requires `deterministic: true` and `replay_safe: true`.
Stateful operators follow a separate path: a positive versioned
`CheckpointedStateful` capability is sufficient, without a stateless
lifecycle claim.

An `Unproven` operator can compile for an ordinary stream plan, but
checkpointed job admission rejects it before any connector opens.
Exactly-once delivery requires checkpoints and therefore also rejects it.

The current Python stream-provider path is the trusted NumPy/JAX
`expression@1` registration installed by `register_numpy` or `register_jax`.
Each accepted data micro-batch calls the provider once with
`(batch, provider_options)`. Callback failures are provider errors and emit no
output. Cancellation is checked before dispatch and after a successful
callback, before emission. The callback runs through `spawn_blocking` and
cannot be preempted once running; if cancellation is observed when it returns,
its successful result is not emitted.

NumPy/JAX stream expressions must depend on `x` and contain neither function
calls nor matrix multiplication, keeping the accepted subset conservatively
row-axis-independent. Reductions, transpose, reshape, constant-only
expressions, and `@` therefore remain batch-only. `table_matmul@1` is also
batch-only. Symbolic programs that explicitly compose `linalg.from_columns`,
allowlisted elementwise operations, exactly one `linalg.matmul`, and
`table.attach_columns` instead lower to the stateless `symbolic_matrix@1`
stream provider. The static `weights` parameter occurs exactly once as that
matmul's direct right operand. The provider receives the table once per
micro-batch and reuses the job-latched weights across calls.

## Static inputs

A static input is an immutable per-job side value — model weights, a reference
matrix, a small lookup table — declared by the plan and supplied by the caller
at runner construction. It is latched once, never re-sent as stream data, and
never treated as a source.

Declarations are data-only: a project-v3 `static_inputs` array whose entries
name an unconnected external input port of a graph node. A table entry pins
the exact Arrow schema; an array entry pins the backend, dtype, and shape. The
[project guide](../projects-guide.md#static-input-declarations) carries the exact
syntax and validation rules.

Python callers supply values through the keyword-only runner argument:

```python
runner = StreamingRunner(
    plan,
    {"input": SourceBinding(source, watermark_policy=DisabledWatermarks())},
    {"output": [SinkBinding.ordinary("archive", sink)]},
    ManagedCheckpointRuntime(".calc-flow-state/weights"),
    static_inputs={"weights": weights_batch},
)
```

`None` normalizes to an empty mapping. Keys must be `str` and values must be
`Batch`; anything else raises `TypeError` before any native construction. The
mapping is defensively copied immediately. Project-backed plans keep rejecting
externally supplied `sources`, `sinks`, `checkpoints`, and `config`, but
`static_inputs` is exempt from that rejection and is required when the plan
declares static inputs. `plan.static_input_ids` returns the declared names,
and `plan.source_binding_ids` excludes them.

Rust supplies static values through the runner builder:

```rust
let runner = StreamingRunner::new(plan, sources, sinks, checkpoints)?
    .with_static_inputs(BTreeMap::from([("weights".to_owned(), weights)]))?;
```

Validation, latching, and digest computation happen exactly once per job,
inside `start`, and complete before any source, operator, sink, or provider
lifecycle method runs. A missing or unexpected input, a wrong batch kind, a
table schema mismatch, an array backend/dtype/shape mismatch, and an
unsupported digest dtype all fail on a `static_inputs.{name}` error path
before sources open. After the latch the job-visible value is frozen: mutating
the caller's mapping, the original Python `Batch`, or externally mutable
NumPy backing memory cannot change what the job observes or what a later
restart compares. Handles are released exactly once on every exit path —
success, cancellation, startup failure, and recovery failure.

A restart with changed static values fails before sources open with a
structured `StreamingRuntimeError` in category `checkpoint_mismatch`.
Keep weights stable for a checkpoint lineage; use a separate lineage when the
calculation needs different static values. Status and errors expose only the
input name and digest information, never the payload.

Run [11_symbolic_static_matrix.py](../../examples/11_symbolic_static_matrix.py)
to check batch/stream parity and one-time weight placement. For digest
encoding, manifest identity, copy boundaries, and provider placement, read
[symbolic compiler design](../symbolic-design.md#static-values-and-matrix-placement).
The [API reference](../api-reference.md) lists the exported static-input types.

## Bounded event-time Join

Finite and streaming plans support inner, left semi, and left anti joins. They
compare equal keys and require the right event time to fall inside the inclusive interval
`[left_time - before, left_time + after]`. The two source lineages must provide
watermark progress so the operator can evict rows that cannot match again.
Run [12_symbolic_stream_join.py](../../examples/12_symbolic_stream_join.py) for
a complete match, then [13_symbolic_relational_dag.py](../../examples/13_symbolic_relational_dag.py)
for nested joins.

Prefer `cf.table.stream_join` for expression composition. The examples above
use root `calc_flow` imports with exact input schemas, ordering declarations,
`JoinTimeBounds`, and `JoinStateLimits`. The
[expression join reference](expressions.md#symbolic-bounded-stream-joins)
defines post-join ordering and nested composition.

The advanced `PipelineBuilder.stream_join` form also requires exact input
schemas and explicit limits; no unbounded defaults exist:

```python
from datetime import timedelta

from calc_flow import ArrowFieldSpec, JoinStateLimits, JoinTimeBounds, PipelineBuilder

fields = (
    ArrowFieldSpec("account_id", "int64", False),
    ArrowFieldSpec("event_time", "timestamp[us]", False),
)
builder = PipelineBuilder("payments").stream_join(
    "payment_join",
    left_schema=fields,
    right_schema=fields,
    left_keys=("account_id",),
    right_keys=("account_id",),
    left_event_time="event_time",
    right_event_time="event_time",
    bounds=JoinTimeBounds(
        before=timedelta(minutes=5),
        after=timedelta(minutes=1),
    ),
    limits=JoinStateLimits(
        max_state_rows_per_side=100_000,
        max_state_bytes_per_side=128 * 1024 * 1024,
        max_matches_per_input_batch=1_000_000,
    ),
    left_prefix="authorization",
    right_prefix="payment",
)
```

Null event times, null keys, and rows strictly older than their own ingress
watermark do not match and are not retained. Equality with the current
watermark is accepted. Output order is deterministic, and checkpoint restore
preserves retained rows, row IDs, counters, and the independent output
frontier. State and match admission failures surface one of the four stable
`reason_code` values on terminal errors; callers should still retain a fallback
for future reason strings.

Set `join_type="left_semi"` for SQL EXISTS semantics on this interval. The first
eligible right witness emits the original left row once. Two equal left rows
each have their own identity. A right row can witness several left rows. For
one left ingress, outputs follow admitted left row order. For one right ingress,
outputs follow right row order and then retained left `(event_time, row_id)`.
Different witnesses can arrive out of event-time order across input messages.

A null time or any null equality key on either side cannot witness a match.
Admission checks a null time, time conversion, null keys, then lateness in that
order. A representable timestamp strictly earlier than its own watermark is
late when its keys are present. An equal timestamp remains eligible. A right
watermark strictly beyond `left_time + after` closes that left interval for
future right witnesses. Right EOF closes all such intervals. Subsequent left
rows still probe retained right rows. Idle keeps the last watermark. An
unwitnessed left row produces zero output when its interval closes.

For a left semi join, the match cap counts newly witnessed left identities in
the complete input Batch. The output uses the declared left schema and column
names. Rust operators preserve its Arrow metadata. Python projects use their
normalized field declarations. The row and byte budgets apply to those actual
output batches. The operator commits match state and output sequence only
after all sends succeed. A collector can have received a prefix before a
later send returns an error. Restart uses the cut and the sink's delivery
contract. A dropped processing future requires job recovery.

Set `join_type="left_anti"` for SQL NOT EXISTS over the same keys and interval.
Each left identity with an eligible right witness produces zero rows. Once
the right watermark moves strictly beyond a left row's inclusive upper bound,
the join emits that row if it has no witness. Right EOF finalizes every
pending left row. A newly arriving left row still probes retained rights
after right EOF. Idle preserves the accepted watermark. A progress release
precedes its outgoing control and follows retained left `(event_time, row_id)`
order. Finite execution finalizes the right side after reading both inputs.

A null left event time, or an on-time left row with any null equality key,
can never match. If admitted by the source, these rows emit immediately in
physical left input order alongside rows whose intervals have already closed.
Source schema and event-time policies apply first. In particular, a symbolic
input declared with a non-null event-time field rejects an Arrow table that
contains a null in that field before starting the join. An unrepresentable
non-null timestamp fails the input even when a key is null. A representable
left timestamp strictly below its own watermark is dropped even with a null
key. Right nulls and late right rows supply no witness.

The anti join uses the declared left schema. Its match cap counts emitted
rows per complete data input. A right watermark or EOF can release more than
that cap in edge-budgeted envelopes. The operator checks the full release
before sending, retaining at most one selection of up to 4,096 rows and the
edge's row limit at a time. Emission failures preserve the prior operator cut.
A sink may have accepted a prefix before a later envelope failed. The sink's
delivery contract applies to that prefix on retry. A cancelled handler future
requires job recovery. Direct Rust callers supply the collector to
`StreamOperator::on_ingress_progress_with_output` for right progress.
Calling `StreamOperator::on_end` closes both inputs, emits any remaining
unwitnessed left rows and releases retained rights before the terminal cut.

The Join has one required table output port named `output`. In an inner join,
every left column is emitted as
`left_prefix__name`, followed by every right column as `right_prefix__name`,
each keeping its input nullability. With the prefixes above the output columns
are `authorization__account_id`, `authorization__event_time`,
`payment__account_id`, and `payment__event_time`; downstream operators and
windows reference these prefixed names.

Each Join node also reports a payload-free status. The
`job.status()["stream_joins"]` mapping keys are node IDs; each value carries
per-side `watermark_micros`, `idle`, and `ended`, retained rows and bytes,
evicted, late, and null drop counters,
`late_affected_batches`, `max_lateness_micros`, plus the node's
`emitted_match_rows`, `state_limit_failures`, and `match_limit_failures`. Jobs
without a Join node report an empty mapping.
Watermarks are the last accepted ingress frontier, initially `None`; idle
preserves that frontier and does not imply EOF. A non-terminal managed restart
exposes restored progress before the running job's startup acknowledgement.
For direct Rust callers, `StreamOperator::on_end` releases the retained
rows on both sides of inner and left semi joins. The terminal native pages
keep the key dictionary. Each released row increments that side's eviction
counter. The terminal checkpoint preserves both physical row frontiers and
the output sequence. Inner and left semi joins emit no rows during this close.
Terminal-manifest recovery validates each Join and publishes its restored ended
ingress observations before operator entry, without starting data-plane
handlers, reopening sources, or repeating `on_end` and final emission.
Rust/Python retain exact integer microseconds.

### Join output materialization and recovery

#### Columnar run core

The crate-private
`crates/calc-flow/src/operator/join/runs.rs` compute core represents each
retained input morsel as an immutable Arrow run with parallel group-ID,
event-time, and physical row-ID columns. A stable `(run ID, row offset)`
locator identifies each retained row. Per-key buckets merge those locators in
`(event_time, row_id)` order, including for out-of-order admission, without
rewriting the run's Arrow payload. Rows whose retain bit is false remain only in the temporary admitted
input and create no persistent run state.

Native probing routes incoming keys through the shared keyed core and searches
only the opposite side's bucket for that group. Inclusive time-window searches
reuse a forward cursor for monotonic same-key probes and use partition-point
searches otherwise. The complete match count is checked before selection
allocation. Parallel incoming/opposite selections preserve `(incoming admitted
position, opposite event_time, opposite row_id)` order. Materialization
translates the selections into source locations and gathers output columns
through Arrow `take` for a single source owner or `interleave` for multiple
owners, preserving direct-consumer projection and dictionary/nested payload
behavior. When a direct expression fuses the sequence columns and a Float64
price product into a Join, each matched pair contributes only those operands.
The output edge's row and byte limits apply to the sequence columns and the
computed product, including any Arrow validity buffers. Other input fields
still count toward retained state. A large discarded field can fit the state
budget even when it exceeds the output edge budget. More matches can then
share one output sequence. Their row order stays the same.

For high fan-out inner joins with non-null flat output and no computed
product, the run core can validate output ranges before delivery and gather
each chunk on demand. Fixed-width output needs only the row count and stride
per morsel. Variable-width output keeps explicit byte-checked boundaries.
Parallel delivery prepares one chunk per active lane and emits the results
in sequence order before preparing the next set of chunks.
An inner join can represent all matched rows with one repeated window
when each incoming key has the same number of retained rows and the
time bounds cover all of them. Each row still reads its own key bucket.
A window known to span runs supplies interleave positions directly.
The gather releases one side's temporary row positions before collecting the
other side. Output columns keep their declared order. Failed delivery leaves
the state and output sequence uncommitted.

An equijoin fused with a terminal product projection can group multiple Arrow
record batches into one output envelope. This applies when a left input
retains no rows and each admitted row has exactly one match. The edge limits
apply to the combined rows and bytes in the envelope.

The run core's `max_state_rows_per_side` charge is the number of live retained
rows. Its `max_state_bytes_per_side` logical charge covers retained Arrow
payload cells, group/time/row-ID and locator columns, run owners, per-key bucket
capacity, and expiration-index capacity. Prospective admission includes the
overlap between existing state and replacement indexes; shared key-store
ownership is outside either per-side charge. These are deterministic logical
limits, not allocator or process-RSS measurements.

Watermark expiry retains the strict predicate
`row_time + extension < opposite_watermark`, so equality does not evict a row.
An ordered expiration partition point selects the expired prefix; per-run and
per-key heads then advance together, empty runs and buckets are released, and
end-of-input expires the complete side. Eviction emits no matched output or
retraction.

Production stream and finite Join execution use this run core. Admission forms
bounded morsels, probes through shared keys and commits runs only after output
acceptance. Compiler output projection is applied during materialization; it
does not select a separate retained-state implementation.

Native layout 12 stores inner join state. Layout 13 for left semi joins and
layout 14 for left anti joins record witnessed rows in left key buckets.
A witness-only update rewrites the affected bucket page at the next checkpoint.
All three layouts store payload and identity pages, key bucket and expiration
indexes, shared keys, control counters and operator metadata. The managed runner
persists `NativeCapture` pages through manifest v4. Direct
`checkpoint()`/`restore()` uses the same encoding and validates page inventory,
run identity and prefixes, row-ID uniqueness and frontiers, locator ordering and
coverage, expiration order, and logical accounting before installing state.
Compatible continuation produces identical subsequent output records and
sequences. Capture reuses clean run identity, bucket, expiration and shared-key
pages and retires removed runs and buckets from its cache. A side starts using
a packed bucket page at 8 to 128 buckets and up to 16,384 stored bucket entries,
including consumed prefixes. The page keeps its slot through sparse and empty
states. An inner Join stores up to 65,536 expiration entries in the same
packed page. Once a packed side exceeds an applicable upper bound, it uses
per-key pages until the state is reset or restored. Restore supports v4
per-key snapshots and packed snapshots with either a combined or a separate
expiration page.
Capture assembles only changes against the previous page lineage and
maintains reservation summaries incrementally.
Persistence applies those changes directly to the previous partition index and
writes only changed payloads plus metadata.
Direct snapshots materialize every page, and each epoch serializes a
complete partition index.

See [Join materialization measurements](benchmarks.md#join-materialization-measurements)
for the maintained wide-payload, fan-out and slow-sink workloads.

## Bounded backward ASOF Join

`cf.table.asof_join` and `TableExpr.asof_join` attach at most one
historical right row to each accepted left row. The inclusive tolerance bounds
quote age, and typed sequence values resolve equal-time ties. Both inputs must
strictly pass the left event time before final output; idle does not close an
input. Unmatched left rows remain, with all right fields nullable.

[35_stream_asof_join.py](../../examples/35_stream_asof_join.py) shows the complete
trade/quote stream using logical input bindings and explicit source watermarks.
It checks no output at equal watermarks and final `quote__price=[10.2, None]`
after progress. Read the [ASOF guide](asof-join-guide.md) for the exact non-null
schema/identity contract, late error/drop policies, whole-operator state and
workspace budgets, composition, and recovery guarantees.

ASOF uses the `stream_asof_join@1` operator identity and semantic checkpoint
state version `3`. Native snapshots require layout/accounting version `12` and
`arrow-columnar-60.2.0` encoding; other native layouts fail closed even when
their semantic version is `3`.
Eligible managed source-history routes can use the separate versioned replay
representation described in
[ASOF recovery](asof-join-guide.md#recovery-status-and-delivery). Its
`job.status()["stream_asof_joins"]` mapping is separate from `stream_joins`.
Python keeps ASOF counters and watermark microseconds as integers. Ordinary
sink replay and opt-in temporary iterable checkpoints
retain the delivery boundaries described in this guide.

## Checkpoints and recovery

Managed jobs and durable sessions publish strict v4 checkpoint manifests.
`StreamRuntimeConfig.checkpointing` defaults to `None`. Convenience streams
resolve it to off, and an explicit `StreamingRunner` resolves it to on. Either
async entry point accepts an explicit `True` or `False`. Other values raise
`TypeError`. Set the mode when creating the job.

```python
options = cf.RunOptions(stream=cf.StreamRuntimeConfig(checkpointing=False))
async with output.stream(source, options=options) as results:
    async for table in results:
        consume(table)
```

For a graph-only Python runner, disabled mode requires omitting managed
storage. Enabled mode, including an omitted config or one that leaves
`checkpointing` unset, requires `RunOptions(checkpoint_directory=path)` or a
`ManagedCheckpointRuntime` passed through `checkpoints=`. Conflicting
mode and storage arguments fail before startup. Rust callers use
`StreamingRunner::without_checkpoints(plan, sources, sinks)`; when supplying a
custom `StreamRuntimeConfig`, set its `checkpointing` field to `false` as well.
The existing Rust `StreamingRunner::new` keeps checkpointing enabled.

Stream sessions keep state in memory when no storage is supplied and still
validate the supplied runtime configuration. Pass `RunOptions(checkpoint_directory=path)`
or use the existing `checkpoints=` argument with a `ManagedCheckpointRuntime`
for durable v4 capture. Durable construction requires effective
`checkpointing=True`. The default `None` resolves to enabled, and `False`
rejects storage. `restore=True` requires storage and selects the
highest complete session epoch. `StreamSession.checkpoint()` captures
synchronously and returns the integer epoch; checkpoint timing fields do not
schedule automatic session captures.

Session recovery also binds the generated watermark column, timestamp unit,
ordered mode and exact out-of-orderness delay. Legacy generated-session
manifests without that configuration cannot be restored; start a new lineage.

See [Run options](../python-api.md#run-options) for supported fields and how the
existing keyword arguments combine with `options=`.

Disabled jobs provide best-effort delivery and accept ordinary sinks. They
reject exactly-once requests, transactional or epoch-idempotent sinks, and
immutable source history before connector lifecycle calls. Unlike enabled
jobs, they admit operators without a proven checkpoint lifecycle. They do not
restore or publish state, and manual checkpoint requests fail explicitly.
Natural EOF still emits final results and closes resources; its
`completed_epoch` is `None`.
Explicit cancellation keeps its existing no-drain contract. Python runners
created from connector-backed project plans continue to use their project
runtime configuration and storage; that entrypoint rejects config overrides.

A very long checkpoint interval remains enabled mode: it retains recovery
bookkeeping and the terminal checkpoint. Zero completed epochs in status does
not identify disabled mode. Compare performance with the chosen mode recorded,
and include checkpoint completion and final cleanup in lifecycle measurements.

`ManagedCheckpointRuntime(root)` owns local manifest and state storage. Keep
one stable root per pipeline lineage. Do not edit, copy partially, or expose
its internal files through an API.

Request a checkpoint while the job is running:

```python
epoch = await job.trigger_checkpoint_async()
assert job.status()["checkpoint"]["last_completed_epoch"] == epoch
```

On Unix platforms, the returned epoch is durable. Operator segments have
been published, the manifest is durable, and the runtime has completed the
required post-manifest protocol before returning success. On Windows, this
acknowledgement does not guarantee recovery after an operating-system crash or
power loss; see [manifest publication and recovery](runtime-envelope.md#manifest-publication-and-recovery).

Starting a compatible plan on the same root selects the latest complete
manifest and validates pipeline fingerprint, source/operator/sink identities,
state versions, and delivery evidence before opening the data gate. A
runtime-tuning change is visible through the runtime-config hash but does not
invalidate semantically compatible state.

Checkpoint-enabled finite jobs publish a terminal checkpoint after final operator
output. A restart from that manifest returns the same terminal epoch without reopening
ended sources or writing final output twice. Connectors such as JetStream
can still contact the broker to finish a durable acknowledgement. Run the proof

```bash
uv run --no-sync python examples/08_streaming_recovery.py
```

### Upgrade Python sessions with shared expressions

An unused input column named `__cf_cse_0` does not by itself require replay.
During [row-local compilation](expressions.md#row-local-compilation), common
subexpression elimination (CSE) assigns temporary names such as `__cf_cse_0`
and skips names read by projections or filters. An older plan could use
`__cf_cse_0` for both an input column and a temporary in cases like these.

- A projection selected `__cf_cse_0` under an alias such as `orig`. The alias
  could return the temporary value.
- Only a filter read `__cf_cse_0`. Testing the temporary value could keep
  the wrong rows.
- Two output columns shared a product that used `__cf_cse_0` only as a factor.
- In a nested calculation, two output columns shared a sum derived from that
  product. A third used the product directly. The input schema also included
  an unused `__cf_cse_2` column.

In all four examples, recompiling changes the native stream plan fingerprint,
even though the last two give the same results as before. `Program.fingerprint`
identifies the Python declaration and stays the same. Session recovery checks
the compiled plan fingerprint (`program.compile_stream().fingerprint` for a
stream-mode Program). The v4 checkpoint format and restore checks are unchanged.

Reopen the session from the original declaration with the same settings and
`restore=True` in `RunOptions`.

- If restore succeeds, keep the checkpoint directory and push only later
  batches. No replay is needed.
- If the plan fingerprint changed, restore raises
  `ConfigError: checkpoint recovery fingerprint differs from the plan`.
  Keep the old directory intact and start a session with a new
  `checkpoint_directory` and `restore=False`. Replay the input batches and any
  explicit watermarks in their original order, then call `checkpoint()`.

### Inspect an offline checkpoint

After a runner or session releases its checkpoint root, run the inspection
command from the repository checkout.

```bash
cargo run --locked -p calc-flow --bin calc-flow-checkpoint -- inspect .calc-flow-state/orders
```

Use the same root passed as `checkpoint_directory` or to
`ManagedCheckpointRuntime`. The command reads the manifest candidates and
reports the highest epoch as one JSON document on standard output. It includes
the report and manifest versions, job kind, epoch, creation time, terminal
status, participant counts, and ended source and operator ingress counts.

The object summary counts direct manifest references and totals their declared
byte lengths by category. For table state, it counts partition roots. Object
contents and the pages reachable through the roots are outside this metadata
inspection. It never starts a job, takes a lineage lease, or changes checkpoint
files. Keep the root offline and stable until the command returns.

Missing checkpoints, legacy v3 manifests, and malformed manifest candidates
produce distinct error codes in JSON on standard error and a nonzero exit
status. A corrupt higher epoch fails inspection even when an older manifest is
readable. Rust callers can request the same projection with the blocking
`calc_flow::inspect_checkpoint(root)` function.

### Verify checkpoint objects

Use the verify command on the same offline, stable root to check the objects
reachable from its latest manifest.

```bash
cargo run --locked -p calc-flow --bin calc-flow-checkpoint -- verify .calc-flow-state/orders
```

Verification checks regular-file paths, lengths, and SHA-256 values for source
history, operator blocks, sink blocks, and native table state. It reads each
native partition index and follows its page references, including objects
written in earlier epochs. Object checks stream the bytes from disk. The
partition-index parser has a 64 MiB limit per index.

The JSON report adds a `verification` object with counts of distinct verified
files, native indexes and pages, and the total verified object bytes. Missing
or damaged objects cause a failed command with a payload-safe JSON error.
The check covers artifact integrity. Startup validates the execution plan and
connector recovery. In Rust, use the blocking
`calc_flow::verify_checkpoint(root)` function.

### Export a checkpoint backup

Choose an unused destination in an existing local directory outside the source
checkpoint root. Keep the source offline and stable during export.

```bash
cargo run --locked -p calc-flow --bin calc-flow-checkpoint -- export .calc-flow-state/orders orders-backup
```

The export writes the latest manifest and the immutable objects it references,
including reachable files from earlier epochs. It verifies lengths and
SHA-256 while copying objects and publishes the manifest last. The JSON report
adds an `export` object with copied object counts and bytes. Inspect or verify
the destination as a managed checkpoint root. A compatible runner or session
can restore using that root.

A failed attempt can leave incomplete files in its reserved destination.
Choose a fresh path if the previous attempt reserved a destination. If final
manifest publication reports an error, verify the destination to determine
whether a complete checkpoint is visible. On Unix, export creates an owner-only
root and synchronizes the copied files and directory entries before manifest
publication. On other platforms,
synchronization covers file contents. An operating-system crash or power loss
can lose directory entries.

Rust callers can use the blocking
`calc_flow::export_checkpoint(root, destination)` function.

### Rehearse a checkpoint upgrade

For a compatible restart, retain the deployed binary, project, and binding
configuration. Acquire a durable checkpoint, stop the job, and verify and
export the offline root. To exercise continued input, use a nonterminal
checkpoint. Request a checkpoint and then cancel the Runner and wait for
cleanup. Inspect the stopped root to record the epoch you actually exported.
Graceful shutdown can publish a terminal cut, which exercises completed-job
recovery.

With an unstarted Python `StreamingRunner` configured for the candidate plan
and managed storage, check the exported v4 runner root before starting it.

```python
report = await runner.preflight_checkpoint_async("orders-backup")
print(report.epoch, report.next_epoch, report.verification.bytes)
```

Preflight checks retained manifest identities and verifies the files reachable
from the same selected epoch. The immutable report has `report_version=1`,
`runtime_config_changed`, and counts of distinct objects, bytes, partition
indexes, and physical pages. A shared Rolling pack counts as one page file.
Keep the root offline and stable during preflight. The check leaves the
runner available for startup, which still validates source positioning,
operator decoding, and sink recovery. Rust callers can use
[`preflight_verified_checkpoint`](rust-api.md#runner-checkpoint-identity-preflight).

To check operator state before an upgrade, use the deeper check on its own.
It includes identity and object verification for the same checkpoint.

```python
validation = await runner.validate_operator_state_async("orders-backup")
print(validation.checkpoint.epoch, validation.checkpoint.verification.bytes)
for node_id, status in validation.operators.items():
    print(node_id, status.value)
```

The immutable `OperatorStateValidationReport` maps each compiled operator ID
to an `OperatorStateValidation` value in `operators`.

- `passed` means an isolated decoder accepted the state and progress under
  the target settings. This covers paged rolling means, snapshot SQL
  (including pending aligned cuts) and native stream ASOF checkpoints.
- `failed` means the node could not restore its state, for example due to
  an incompatible layout, inconsistent progress or a smaller state budget.
  Check every result before proceeding. A returned report can contain failures.
- `not_covered` applies to opaque rolling state, ASOF checkpoints that need
  source replay and other unsupported operators. These nodes still require
  a recovery rehearsal.

Rolling validation requires a v4 Runner table checkpoint for two row-based
means over the same Float64 input. It restores the history and any rows
waiting for a watermark under the target `checkpoint_inflight_max_bytes`
and the operator's retained-state limits. Each operator is checked in
isolation. A pass does not establish that all operators can load at once
or that a durable session can resume.

An incompatible runner identity, unsupported manifest or opaque operator
state version, inconsistent terminal progress, or failed object verification
raises an exception. Startup and validation both require the sources and
operator inputs to agree on whether all have ended. Individual inputs can
finish earlier. Object verification still streams every referenced file.
If the manifest already proves a node exceeds its byte budget, validation
skips loading its blocks for decoding. Row counts and decoded memory use
can require a full restore in isolation.

The check reads a stable offline root without opening connectors, acquiring
a storage lease or writing checkpoints. It discards decoded state and leaves
the runner available for startup. Concurrent startup or preflight raises
`RuntimeError`.
Python cancellation waits for the check to release its resources and the
runner. A blocking read can delay cancellation. Source cursors and sink
transactions remain unchecked. Normal preflight, execution and restore do
no extra decoding.

Keep a verified copy for rollback and use a separate copy for each attempted start.
Keep the project's plan and participant identities stable, and give the
explicit Runner the new checkpoint directory. Isolate every connector that
can acknowledge source progress, resolve sink transactions, or deliver
output. When checkpoint transaction references can reach production, limit
the artifact rehearsal to offline checks until those references can be
resolved in isolation.

In the isolated run, confirm the source can resume at the saved position.
Compare each named output with the deployed version over the same replay
interval and watermark boundaries. Publish and verify a new checkpoint,
restart again, and check the next output suffix. Record the source position,
epochs, output comparison, and the oldest and newest replayable positions
observed for each source.

For a change that requires a new lineage, build state in a fresh root from
enough retained input to reconstruct the candidate's windows, joins, or
aggregates. Compare old and new outputs from the same agreed source and
watermark cut. Preserve the old root until the rollback window closes. Before
using it again, reconcile source acknowledgements and any production sink
effects that occurred after its saved cut.

## Job lifecycle

The operations below control an explicit `StreamingJob`. A `StreamResults`
context also owns its job: cancelling iteration or exiting the context cancels
and settles its live work.

| Operation                    | Meaning                                                        |
|------------------------------|----------------------------------------------------------------|
| `status()`                   | Fresh synchronous, payload-safe observation                    |
| `trigger_checkpoint_async()` | Publish and await one durable epoch                            |
| `shutdown_async()`           | Stop admission, drain accepted work, publish terminal progress |
| `cancel_async()`             | Cancel work and await bounded cleanup                          |
| `wait_async()`               | Observe natural terminal completion without changing state     |

Cancelling a task that is only awaiting `wait_async()` does not cancel the
job. Call `cancel_async()` explicitly. A runner can start once, and a job is the
sole lifecycle owner; create a fresh plan, bindings, and runner for a restart.

Blocking `start`, `trigger_checkpoint`, `shutdown`, `cancel`, and `wait`
variants exist for Python callers outside an event loop. They reject an
active event loop; async applications should always use the async forms.

## Runtime tuning and backpressure

`StreamRuntimeConfig` controls checkpoint mode, interval and timeout, per-edge
row and byte budgets, and retained epochs. These values affect runtime
behavior and the diagnostic config hash, not the semantic plan fingerprint.

Choose an `EdgeBudget` large enough for the largest admitted source batch and
the number of simultaneous control envelopes. Rows and envelopes each have an
independent `max_rows` bound; bytes have `max_bytes`. A source declaration that
can exceed the effective edge budget fails before open.
The default permits 1,000,000 queued rows and has no byte ceiling below the
native address-space limit. Set `EdgeBudget(max_rows=..., max_bytes=...)` to
choose an explicit byte ceiling. Explicit row budgets and source declarations
may exceed 1,000,000 rows; both dimensions must be positive and fit the native
address space. Project-v3 JSON keeps the historical
10,000-row and 64 MiB defaults when budget fields are omitted from its required
`options` object, including `options: {}`, so existing project fingerprints
remain stable.
Explicit project budgets retain their values, including the new constructor
defaults of 1,000,000 rows and no smaller byte ceiling.

This is a maximum batch size and queue budget. A materialized Arrow source
keeps existing record-batch boundaries and splits records that exceed the
selected budget. Existing small Arrow chunks stay small. Iterable sources
preserve caller-provided batch boundaries and reject oversized batches rather
than combining or splitting them. Neither path waits to assemble a full
1,000,000-row batch. Explicit budgets remain strict: the runtime never expands
a supplied budget or splits a whole snapshot relation to make it fit. Larger batches can improve throughput while increasing
per-batch latency and working memory.
Snapshot SQL ingress requires whole relations rather than slices, as described
in [snapshot SQL](#complete-replacement-snapshot-sql).

Each stream SQL or expression node accounts for its own DataFusion memory
reservations without an implicit byte limit. Explicit operator state budgets
and edge budgets remain separate from these execution-memory reservations;
edge backpressure does not impose a total runtime or process memory limit.

Native ASOF selection and materialization use prepaid workspace. ASOF reuses
complete Arrow columns when all pending left rows and their right matches
form two fresh runs in output order with unique key-time pairs. Other selections
use columnar row locators. Finalization prefixes follow the explicit edge
budget and shrink when workspace or output bytes require it.
Warm ordered Float64 rolling mean and compatible dual-SMA use whole-entity CPU
lanes, retaining each entity's arithmetic order. Small, unsupported or severely
skewed inputs keep their serial paths. Window and cumulative SQL aggregates
retain their ordered state updates and compensated accumulators.

For exact timestamps, [columnar cross-section execution](runtime-envelope.md#columnar-cross-section-execution)
supports flat Arrow payloads, `Float64` measures, one `Utf8` entity and one
`UInt64` sequence. Regression also accepts a `UInt64` predictor. Finite input
can have one `Utf8` partition key. Both finite input and unpartitioned streams
with nondecreasing event times can reorder rows at time ties. The columnar
stream path also requires zero allowed lateness and a late policy of `error`
or `drop`. Watermarks still close groups, and pending groups remain subject to
the configured state budget.

### Cross-section execution choices

Cross-section calculations support `session`, `collect` and `stream`. The [portable package](../getting-started.md#install-published-packages)
also includes `SourceBinding.from_complete_ticks` and `Runtime.single_worker()`.

When one consumer needs both the mean and the deviation from that mean,
select them together using the same input column and group. For example,
suppose `quotes` declares `event_time` as its event time, `symbol` as its
entity key and `sequence` as its sequence key. For a Float64 column `x`,
the following projection shares one cross-section node and emits both
values in each output batch.

```python
from calc_flow import cs, exact_time

group = exact_time(quotes["event_time"])
result = quotes.select(
    "sequence",
    mean=cs.mean(quotes["x"], group=group),
    demean=cs.demean(quotes["x"], group=group),
)
```

This preserves the input watermark cadence and avoids a second stream job.
It assumes the consumer can accept both columns together. Each output batch
also carries the `sequence` column from the input. Other compatible `cs`
outputs can share this projection, including ranks and quantile masks.

When the caller already has each batch, use a synchronous session. Supply
an explicit watermark only when the input is complete through that time.
For example, `parts` can yield pairs of Arrow tables and UTC datetimes.

```python
from calc_flow import SourceProvidedWatermarks

with result.session(watermarks=SourceProvidedWatermarks()) as session:
    tables = [session.push(part, watermark=end) for part, end in parts]
    tables.append(session.finish())
```

The same session also accepts partial time groups. Omit the watermark on a
partial push and use `advance(end)` when the group is complete. The default
ordered policy keeps the latest timestamp open. Session calls run on the
calling thread and can block an event loop for the duration of a push.

For an asynchronous replay of a fully materialized `history` matching
`quotes`, pack complete timestamps across Arrow chunks. This example
limits each batch to 32,000 rows and 64 MiB. The source emits a watermark
at the last timestamp in each batch, including the last batch.

```python
import calc_flow as cf

runtime = cf.Runtime.single_worker()
budget = cf.EdgeBudget(max_rows=32_000, max_bytes=64 << 20)
source = cf.SourceBinding.from_complete_ticks(
    history, event_time="event_time", budget=budget
)


async def replay_ticks():
    async with result.stream(source, runtime=runtime) as results:
        return [table async for table in results]
```

This factory validates non-null, nondecreasing microsecond timestamps and
checks that each timestamp fits the budget. It changes message, cursor and
watermark boundaries. Use the original source for live data, replayable
cursors or required intermediate progress. Packing larger batches can delay
the first result. A higher edge budget alone leaves original chunks intact.

All `Runtime.single_worker()` instances share one Tokio worker. This option
can reduce scheduling overhead for a small stream, while unrelated default
runtimes keep their normal scheduling. Python callbacks stay on their event
loop. Processor affinity is a separate deployment choice. For a dedicated
Linux process, `taskset -c 20 python stream_job.py` selects logical CPU 20
when available. The library never changes process affinity.

### State limits

Rolling, cross-section and window nodes default to the JSON counter range,
9,007,199,254,740,991 rows and logical bytes, without a smaller implicit state
budget. Rust callers can set a finite `StateBudget` on the operator before
compiling the stream. Project-created nodes use the default. A callback that
exceeds either explicitly configured limit fails
before it commits new state; recovery rejects snapshots above the selected
limit. These logical charges do not count checkpoint copies or total process
memory.

Backpressure is expected. A slow sink eventually awaits upstream sends. Do not
hide that signal behind an unbounded queue inside a connector. If the external
transport cannot pause, declare the loss explicitly and use a best-effort
route.

Stream sessions drain their internal queues synchronously. `edge_budget`
bounds each input and internal message. One call can queue and return
multiple chunks, so total memory use also depends on the number of emissions
and the operator state. See [stream sessions](python-api.md#stream-sessions).

## Native Table indicators

`cf.ts.rsi(price, period=14)` and
`cf.ts.atr(high, low, close, period=14)` use the same native Wilder transitions
in collection and continuous streams. Declare non-empty entity and sequence
keys and non-null UTC microsecond event time, as in the
[batch indicator example](batch-guide.md#native-rsi-and-atr). Inputs must be
float32/float64 columns from the same row lineage and temporal order; outputs
are nullable float64. Null/NaN resets the complete segment. Initialization
needs one price/close followed by `period` differences/true ranges. See the
[numerical contract](../array-engine/rust-api.md#native-rsi-and-atr) for validation and arithmetic.

State is shared by outputs with identical operands, period and numerical
semantics, independently within each entity. Aliases do not advance a group
twice. RSI and ATR can coexist with lag, windows and cumulative summaries.
Pure indicator nodes and indicator nodes combined with Float64 Rows numeric
outputs use the typed state-table slab. Mixed nodes with other rolling families
retain the general resource/worker path until those families migrate. Existing
late-row policies and `with_late_output` remain applicable. Dropped or routed
late rows do not update the indicator.

Input admission checks infinity and the ATR high/low domain before accepting
the envelope. Differences and gaps depend on finalized entity order, so
arithmetic errors may surface on a later watermark or EOF. Each finalization
prepares the entire candidate and all output chunks before emitting any row.
A preparation failure preserves committed numerical state, pending rows,
ordering proofs, frontiers, output sequences and metrics. A numerical error
in an already accepted row does not make that row replaceable by retrying its
original input. Recovery follows the source replay and job failure contract.
Existing delivery rules still apply if an emission fails after a prepared
chunk has already been accepted downstream.

Rust `RollingOperator::set_state_budget` supplies the existing limit. Supported
indicator/numeric slab nodes use the standard state-table charge and
checkpoint-copy exclusion. For an indicator node still on the legacy
mixed-family path, `max_bytes` covers all simultaneously participating committed
state, isolated candidates, prepared outputs, scratch and live encoded
checkpoint/restore segments. This includes old rolling outputs in that mixed
node. Shared Arrow allocations are charged once at their
observable ownership boundary; distinct copies are separate. `max_rows`
retains its existing entity/history/pending-row meaning. Old-only nodes keep
retained-state accounting and checkpoint-copy exclusion, even with explicit
layout 5 or 6. The defaults remain 9,007,199,254,740,991 rows and logical bytes,
with no smaller implicit cap or new Python/project setting. These charges
do not bound process RSS, independent operators, queues or transferred results.
Retained logical charges count observable Arrow buffer capacity/extent and
identifiable Array/container descriptors. Private immutable Buffer owner control
blocks are excluded because their shared identity is not exposed; construction
reservations may conservatively include their overhead.
Pure accounting owner-key/reservation indexes are not recursively charged;
they may only reference already funded owners and numeric charges. This
excludes no computational or payload containers and does not shorten their
funded lifetime when ownership moves into a lease.

Legacy layouts 5 and 6 persist complete indicator state and fingerprints
alongside mixed history and pending rows. Asynchronous checkpoint preparation admits encoding
work before allocation. Capture reuses immutable prepared bytes for the exact
revision; a direct synchronous capture of an unprepared revision fails with a
preparation error. Unchanged payload bytes may be shared across epochs, while
each epoch receives its own state inventory. Reset invalidates old preparations
and prevents stale worker commits; live workers and captures keep their credit
until their owners settle or drop. A lower budget must still admit those owners.

Managed local recovery validates metadata, encoded lengths, checksums, schema,
indicator groups and numerical state before opening source or sink connectors.
Ordinary and terminal manifests receive the same validation, including
old-only declarations using layout 5 or 6. Diagnostic errors retain the operator
identity and safe `state.*` path without echoing checkpoint values or unknown
metadata keys. Existing layouts 1–4 keep their compatibility rules.


MACD components keep declaration layout 6. `ts.macd_components` shares one
complete group across aliases, subsets and named output forks. Each group retains
56 logical numerical bytes, including all five parameters and all three EWMA
states. Pure indicator nodes and indicator nodes combined with Float64 Rows
numeric outputs persist those bits in layout-7 keyed recurrence columns. Mixed
nodes with other rolling families retain their layout-5/6 worker payloads until
those families migrate. Missing prices can carry a valid line and continue
updating the signal; Inf/generated NaN follow existing EWMA arithmetic. Managed
recovery validates the full group and identity before connectors open.

## Status and diagnostics

Status includes job state, terminal cause, requested/effective delivery, task
counts, watermark, bounded edge/source/operator/sink metrics, per-node Join
state, and checkpoint summary. It intentionally excludes row data, cursor
payloads, pre-commit payloads, connector internals, secret values, and
filesystem paths.

Terminal outcomes are `completed`, `cancelled`, `failed`, or
`recovery_required` and include payload-safe structured errors. Preserve these
categories in application logs; do not replace them with raw connector
exceptions that might contain credentials or data.

## Production checklist

- Freeze exact schemas whenever the transport can provide them.
- Make each `Data` cursor represent the accepted cut after the batch.
- Bound source batches and connector-internal buffers.
- Pick a watermark policy that matches transport behavior.
- Request the weakest delivery contract that is correct, then confirm the
  effective proof in status.
- Use stable pipeline, binding, sink, state-root, and connector identities
  across restart.
- Put credentials in secret resolvers, never project options.
- Exercise checkpoint, graceful shutdown, explicit cancellation, source
  failure, sink failure, and restart before deployment.
- Monitor watermark stalls, edge saturation, checkpoint failures, task errors,
  and retained state size.

For the underlying message, progress, and checkpoint invariants, continue with
the [stream message envelope](runtime-envelope.md). For component ownership,
read the [design and architecture guide](../design.md).

## Restricted replacement aggregates

A `latest_relation` graph may feed complete snapshots into ordinary single-alias
SQL or DataFrame aggregates. The admitted SQL is one SELECT over one occurrence
of one input, projecting direct group keys and SUM/COUNT/MIN/MAX/AVG of direct
columns (COUNT also accepts `*`). FROM must use the declared bare input alias;
schema/catalog-qualified relations and table-alias column renaming are outside
this replacement allowlist. Column qualifiers must match that input alias or
its explicit SQL table alias. Keys support Boolean, integers and strings;
numeric reducers support ordinary integers/floats. DISTINCT, aggregate modifiers,
computed operands/finalizers, WHERE/HAVING, ORDER/LIMIT, CTEs, joins, UDFs and
other unproved shapes are rejected before sources open. Put supported row-local
filters/projections in separate nodes. Append sources remain append events.

Each replacement consumer requires an explicit `sql_replacement_state_budget`;
missing budgets and `sql_compact_state_budget` conflicts fail before input binding
or iterator acquisition. Rust full `StreamRuntimeConfig` literals must add the
new field or use `..Default::default()`. The default None leaves legacy runtime
hashes unchanged. Exported graphs persist the update choice; provide the budget
again to the runner after reload.

Row limits are inclusive and independently bound the latest input, candidate and
prepared output. Byte limits cover committed input, new candidate, prepared
output, metadata and live checkpoint segments simultaneously. Accounting version
1 charges each role conservatively, including reachable Arrow backing for slices:
`512 + schema IPC bytes + Σ(256 + Σarray.get_array_memory_size())`, plus prepaid
metadata and segment capacity/descriptor leases. It does not measure RSS or
replace DataFusion scratch reservations or whole-event edge limits.
`sql_state_budget`, when also supplied, limits each latest input rather than
accumulating replaced versions. `sql_snapshot_state_budget` remains separate.

All RecordBatches in one Batch form one update and one emission. Empty Data
initializes/clears a relation; no Data emits nothing. EOF/control events do not
repeat results. Candidates commit only after successful output emission, with no
subsequent fallible await. Query failure, budget failure, cancellation and rejected
emission preserve the prior state. This is one operator's transaction boundary;
it adds no external sink rollback or exactly-once guarantee.

Replacement state uses `replacement_policy=single_alias_v1`, state version 3,
layout 6, `state_kind=sql_replacement` and accounting version 1. Checkpoints
explicitly distinguish uninitialized from initialized empty input. Restore
validates identity/schema/checksums/budget before installation, does not re-emit,
and the next event replaces the restored relation. Append SQL keeps state version
2 and layouts 3/4/5. Cross-policy restores fail. The capability inventory lists
layout 6 conditionally; its default SQL state version remains 2.
