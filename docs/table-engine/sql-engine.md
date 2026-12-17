# SQL engine

[Table engine](README.md) · [Streaming engine](streaming-engine.md)

Calc Flow runs read-only SQL over Arrow tables with Apache DataFusion. A SQL
stage participates in the same lazy relation graph as typed expressions,
native rolling operators, and supported streaming operators. The program's
execution mode determines which rows a query can read and what each result
event represents.

- [Declare a SQL stage](#declare-a-sql-stage)
- [Follow a query through the engine](#follow-a-query-through-the-engine)
- [Choose the input history and output updates](#choose-the-input-history-and-output-updates)
- [Run one SQL program in batch and stream modes](#run-one-sql-program-in-batch-and-stream-modes)
- [Choose a join, window, or history operator](#choose-a-join-window-or-history-operator)
- [Bound state and output memory](#bound-state-and-output-memory)
- [Inspect and tune SQL execution](#inspect-and-tune-sql-execution)
- [Plan for recovery](#plan-for-recovery)

## Declare a SQL stage

Use `table.sql(query)` to expose one table as `input`. Use
`cf.sql(query, /, **tables)` to give each relation an explicit alias. In both
forms, runtime inputs use the declaration's logical names. For example, in
`cf.sql("SELECT amount FROM trades", trades=source)`, if `source` is declared
with `cf.table_input("orders", schema=...)`, bind `{"orders": arrow_table}`
when collecting. The query looks up `trades` and the application binds `orders`.

Each ordinary SQL stage accepts one read-only `SELECT` statement, including
supported nonrecursive CTEs. The input bindings define the query's table
namespace. Alias names are portable identifiers and must be unique after
ASCII case folding. Use explicit output aliases when a join would otherwise
produce duplicate field names. Calc Flow rejects write and utility statements,
multiple statements, recursive CTEs, and the `generate_series` and `range`
table generators.

Arrow schemas supply types and nullability. DataFusion resolves SQL
operators, functions and coercions during planning. Use explicit `CAST` when
a downstream stage requires a particular Arrow type or when an expression's
implicit coercion would change its precision. SQL NULL follows standard
three-valued logic, so `WHERE` selects rows whose predicate is true. Floating
NaN is a value distinct from NULL. Typed DataFrame arithmetic uses its own
same-type operand checks. See the [SQL expression reference](expressions.md#sql-composition)
and [typed Python and Rust declarations](relational-frontends.md).

Use built-in functions or explicitly registered scalar UDFs with exact Arrow
signatures. A Python function passed to `pipe` builds a declaration once.
A registered Python UDF executes on Arrow batches during the query. Streams
check function volatility and reject nondeterministic functions such as
wall-clock built-ins to preserve replay semantics. See
[registered scalar functions](batch-guide.md#registered-scalar-functions).

## Follow a query through the engine

1. **Declare and infer.** The SQL stage stores a validated query and its
   relation bindings. `Program.collect_schema()` derives the output field order,
   types and nullability from declared schemas without reading rows.
   `Program.analyze()` also reports the known history, update, ordering and
   lifecycle facts.
2. **Compile.** The declaration lowers to a native graph. Compilation checks
   ports, exact schemas where required, UDF registrations and the selected
   batch or streaming lifecycle. Supported relational SQL dialect forms can
   lower to native joins, event windows or bounded-history operators.
3. **Bind Arrow input.** For an ordinary DataFusion execution, the engine
   registers the input record batches as in-memory relations under the
   declared aliases. The registrations are scoped to the query. Ordinary
   batch queries share a lazily initialized session within one run.
4. **Plan and execute.** DataFusion constructs logical and physical plans for
   the bound tables, then executes operators such as scans, filters, joins,
   sorts and aggregates. Proven native paths can execute projection,
   row-local work or compact stream state directly. A query can allocate
   intermediate data and produce new Arrow buffers for computed columns.
5. **Consume.** Named collection returns Arrow tables. A continuous
   `Program.stream` yields named Arrow results, and an explicit runner can
   deliver the same graph outputs to bound sinks.

A SQL result has a new row lineage. Downstream row-local expressions can use
its projected columns. For entity-ordered rolling, declare the order at
ingress and normally compute the feature before SQL. `ORDER BY` orders a SQL
result but does not establish the entity, event-time and sequence facts that
native temporal operators require. A deterministic row-local single-input SQL
stage can feed a fixed UTC event window when it passes through or purely
renames the event-time column. See
[fixed UTC event windows](relational-frontends.md#fixed-utc-event-windows).

## Choose the input history and output updates

| Entry point or mode                                          | Relation visible to the query                                       | Result boundary                                       |
|--------------------------------------------------------------|---------------------------------------------------------------------|-------------------------------------------------------|
| Batch `sql`                                                  | Complete supplied Arrow relations, including named inputs           | One collected result per requested output             |
| Append stream `sql` with a row-local query                   | Current input batch                                                 | Batch-local rows                                      |
| Append stream `sql` with an ordinary aggregate or `GROUP BY` | Accepted input history through the current batch                    | Full cumulative snapshot after each input batch       |
| `changelog_sql`                                              | Accepted history with an admitted compact aggregate                 | Retract/upsert rows for changes to the visible result |
| `snapshot_sql`                                               | Latest whole-table image of each alias after all aliases initialize | Full result after each replacement                    |
| `aligned_snapshot_sql`                                       | Whole-table image of each alias at the same `cut_id`                | One full result per complete cut                      |
| Restricted aggregate in a `latest_relation` program          | Latest complete relation presented by its single input              | Full aggregate of that replacement                    |

Ordinary append SQL supports one alias and the exact-schema multi-alias
`UNION ALL` subset. Union preserves duplicates and each source's arrival
order, with results across sources interleaved by the runner. In a
batch-local query, `ORDER BY`, `LIMIT`, and ordinary analytic `OVER`
operate on the current batch. For a cumulative aggregate, final
`ORDER BY` and `LIMIT` operate on each cumulative snapshot.
[Union rules](relational-frontends.md#same-schema-union) ·
[Detailed append SQL rules](streaming-guide.md#stream-ownership-and-sql-boundaries)

**Cumulative snapshot.** Eligible aggregates update compact state using only
new input rows. The emitted table still contains every visible group.
With the default DataFusion configuration, eligible grouped `AVG` queries
over Arrow `Int32` columns use compact state and produce nullable `Float64`.
A nonempty retained `Int32` AVG lineage resumes in retained mode. Rolling back
a newly compact `Int32` AVG lineage to a release predating this support requires
replay.
A top-level `SQRT` of an eligible aggregate such as `SQRT(SUM(value))` can
use compact state. DataFusion evaluates the final projection on each prefix,
including null and negative inputs. Existing retained state continues in
retained mode. An older reader that lacks this compact projection requires
replay. Unsupported aggregate shapes can use retained-history execution, which
runs the query again over accepted input. The output includes earlier groups
even if they were untouched in the current batch. If a downstream append
operator consumes these results, it sees those repeated groups as new rows.

**Changelog.** Select `cf.changelog_sql` or `TableExpr.changelog_sql` for one
supported compact aggregate over one alias. A changed group emits a
`retract` with the previous row and an `upsert` with the new row in the
`_cf_op` column. Group identity must remain visible in the projection.
Outer `ORDER BY` and `LIMIT` are disallowed. A consumer applies the changes
to its own materialized relation.
[Changelog schema and recovery](streaming-guide.md#changelog-aggregate-output)

**Complete replacement.** Use `cf.snapshot_sql(query, **tables)` when each
message carries a full relation image, such as a current quote table. An
explicit empty table initializes or clears that input. Each initialized input
contributes its most recent whole table. The result goes directly to a sink.
Use a `latest_relation` program and a restricted single-input aggregate when a
downstream aggregate must replace previous snapshots instead of appending
them. That path requires its own state budget.
[Snapshot SQL](snapshot-sql-native.md) ·
[Restricted replacement aggregates](streaming-guide.md#restricted-replacement-aggregates)

**Version-aligned replacement.** Use `cf.aligned_snapshot_sql` when combining
different application versions would give an invalid result. If prices arrive
for versions 41 and 42 before positions arrive for 41, the query pairs the
two relations for 41 and keeps prices for 42 pending. Each source must
support lossless, exact replay of complete relations and their `cut_id`
values. See [version-aligned snapshot SQL](streaming-guide.md#version-aligned-snapshot-sql).

Use the query analysis report to check the intended comparison boundary.
For example, compare one stream batch with the same finite input for
row-local SQL, or compare a final aggregate snapshot at all-source EOF with
the same accepted history supplied as one finite input. Strict portability
also checks the requested ordering and update interpretation.
[History and portability](query-history-portability.md)

## Run one SQL program in batch and stream modes

This program groups trades by symbol. The finite program reads all four rows
and returns one totals table. The first stream batch emits both groups, and
the second updates `a` while repeating `b` in the cumulative snapshot.

```python
from __future__ import annotations

import asyncio

import pyarrow as pa

import calc_flow as cf


SCHEMA = pa.schema([("symbol", pa.string()), ("delta", pa.int64())])


async def stream_totals(
    program: cf.Program, batches: tuple[pa.Table, ...]
) -> list[dict[str, list[object]]]:
    async def source():
        for batch in batches:
            yield batch

    async with program.stream({"trades": source()}) as events:
        return [event.table.to_pydict() async for event in events]


def main() -> None:
    first = pa.table({"symbol": ["a", "b"], "delta": [2, 5]}, schema=SCHEMA)
    second = pa.table({"symbol": ["a", "a"], "delta": [-1, 3]}, schema=SCHEMA)
    trades = cf.table_input("trades", schema=SCHEMA)
    totals = cf.sql(
        "SELECT symbol, SUM(delta) AS total FROM events "
        "GROUP BY symbol ORDER BY symbol",
        events=trades,
    )
    batch = cf.Program("trade-totals", mode="batch", outputs={"totals": totals})
    stream = batch.for_mode("stream")
    expected_first = {"symbol": ["a", "b"], "total": [2, 5]}
    expected_last = {"symbol": ["a", "b"], "total": [4, 5]}

    collected = batch.collect({"trades": pa.concat_tables([first, second])})
    if collected["totals"].to_pydict() != expected_last:
        raise RuntimeError("unexpected batch totals")
    if asyncio.run(stream_totals(stream, (first, second))) != [
        expected_first,
        expected_last,
    ]:
        raise RuntimeError("unexpected cumulative snapshots")


if __name__ == "__main__":
    main()
```

For an existing executable counterpart, run
`uv run --no-sync python -O examples/29_sql_stream_switch.py`. It checks a
finite result of `6` and streaming snapshots of `1` and `6`. Use
[example 32](../../examples/32_sql_expression_pipeline.py) to compose
row expressions, SQL and named outputs, and
[example 02](../../examples/02_sql_join.py) to bind two finite SQL inputs.

## Choose a join, window, or history operator

| Calculation                                                                     | Declare it with                                        | Time or history boundary                          |
|---------------------------------------------------------------------------------|--------------------------------------------------------|---------------------------------------------------|
| Join complete relations or use a subquery                                       | Batch SQL with named aliases                           | All supplied tables                               |
| Match earlier observations across live inputs                                   | `ASOF_JOIN(...)` or `asof_join(...)`                   | Bounded backward tolerance and watermark finality |
| Join two bounded event-time relations                                           | Supported interval-join SQL or DataFrame declaration   | Time bounds, watermarks and late-data policy      |
| Group values in event-time windows                                              | `CF_TUMBLE` / `CF_HOP` or the typed window declaration | Fixed UTC windows closed by event-time progress   |
| Apply a cross-batch rolling feature by entity                                   | Native `ts` expressions before SQL                     | Declared row or time window and entity order      |
| Sort, deduplicate or calculate supported analytic columns over complete history | Explicit bounded order, DISTINCT or analytic OVER      | All-source EOF or a supported closed-window cut   |

DataFusion's `ASOF JOIN … MATCH_CONDITION` syntax is batch-only. It uses
DataFusion's finite join implementation. The separate `ASOF_JOIN(...)` form
uses Calc Flow's native stateful operator and supports a declared tolerance,
ordering keys, and stream recovery. Choose based on the desired matching and
finality rules. [ASOF guide](asof-join-guide.md) ·
[Bounded event-time joins](streaming-guide.md#bounded-event-time-join)

The complete-history operators require explicit bounds and ordering facts
where applicable. Their final results require the declared cutoff to actually
close. A plain append SQL query with `DISTINCT`, `ORDER BY … LIMIT`, or
`OVER` follows the ordinary batch-local or aggregate snapshot rules.
[Bounded DISTINCT](bounded-global-distinct.md) ·
[Bounded order and top-k](bounded-global-ordering.md) ·
[Bounded analytic OVER](bounded-analytic-over.md)

## Bound state and output memory

- `sql_state_budget` limits cumulative accepted input for append SQL aggregates,
  including aggregates that compact. In the restricted replacement path it
  applies to each latest input.
- `sql_compact_state_budget` requires a supported compact plan at aggregate SQL
  nodes and bounds live groups and owned bytes. A compact update can need
  enough space for installed and candidate state at the same time. Empty or
  nonempty inputs can trigger different points in the planner's admission
  checks. In particular, ordered compact `LAST_VALUE` can defer its physical
  proof until nonempty input. [Compact SQL admission](streaming-guide.md#compact-ordered-last_value)
- `sql_snapshot_state_budget` covers the latest relations for `snapshot_sql`
  or pending cuts for `aligned_snapshot_sql`, including candidate state and
  held checkpoint segments. `sql_replacement_state_budget` covers the restricted
  replacement aggregate's input, candidate and output state. Edge budgets separately
  limit whole messages carried between operators.
- General DataFusion SQL result collection caps output at 100 million rows
  or 1 GiB of visible Arrow slices. An output record batch can already have
  allocated before collection checks its size. Operator state budgets,
  output collection limits and DataFusion execution reservations account for
  different allocations. Process RSS depends on the complete graph,
  concurrent work, retained buffers and the allocator.

Read [stream ownership and SQL boundaries](streaming-guide.md#stream-ownership-and-sql-boundaries)
for the accounting rules and errors. Use the [runtime tuning guide](streaming-guide.md#runtime-tuning-and-backpressure)
for queue sizing, input microbatches and execution limits.

## Inspect and tune SQL execution

- Inspect `Program.analyze()` and `Program.explain()` for schema, declared
  history, execution support and ordering facts. Compare those facts with the
  shape and types of the actual inputs before interpreting timing.
- Native SQL keeps a parsed statement. Eligible immutable row-local stream
  stages can reuse compiled expression steps when the schema matches.
  Column-only batch expression projections can share their input Arrow arrays.
  Eligible bounded rolling SQL can take a native rewrite after the physical
  ordering and compatibility proof.
- The default DataFusion configuration uses one fixed partition.
  `DataFusionConfig` controls execution batch size, partition policy, rolling
  rewrites and diagnostics. The configured partition count is subject to
  work-size caps. SQL state transitions and stream task scheduling have
  separate controls.
- Batch and standalone DataFusion query metrics break out planning,
  execution, output rows and repartition or sort work. A native direct
  projection contributes node timing. Enable diagnostics to examine
  physical plan or rewrite details. Stream SQL uses runner callback
  metrics and skips per-query history.

[Configuration and telemetry](sql-datafusion-performance.md#configuration) ·
[Rolling rewrite proof and fallback](sql-datafusion-performance.md#rolling-rewrite-boundary)

## Plan for recovery

The streaming runner can checkpoint append SQL's compact, retained or ordered
state. Snapshot SQL and restricted replacement aggregates have distinct state
contracts. A restored stream continues from its committed input and state.
An ordinary batch query runs from its supplied finite inputs. Queries and
restored state depend on exact schemas, resolved configuration and engine
identity. For example, DataFusion 56 rejects SQL checkpoint state from
DataFusion 55. Use the checkpoint's runtime to resume that lineage, or replay
from a new lineage on the upgraded runtime.

[SQL aggregate recovery compatibility](streaming-guide.md#sql-aggregate-recovery-compatibility) ·
[Streaming checkpoints and recovery](streaming-guide.md#checkpoints-and-recovery)
