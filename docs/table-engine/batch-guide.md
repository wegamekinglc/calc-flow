# Batch calculations

[Table engine](README.md) / [SQL engine](sql-engine.md)

Use `cf.compute(data, build)` when a complete Arrow input is available and the
calculation needs no ordering declaration.
The builder composes immutable table expressions and the result is a
`pyarrow.Table`. Supported Arrow schema, default names, and the internal
runtime are selected automatically. See [installation](../getting-started.md).

## Expressions, projection, and filtering

Run [01_datafusion_pipeline.py](../../examples/01_datafusion_pipeline.py):

```bash
uv run --no-sync python examples/01_datafusion_pipeline.py
```

The example's reusable builder calculates gross amounts and a floating fee,
filters derived values, and selects the final columns:

```python
import calc_flow as cf
import pyarrow as pa

data = pa.table(
    {
        "order_id": ["A-100", "A-101", "A-102"],
        "quantity": [3, 1, 4],
        "unit_price": [10, 12, 10],
    }
)


def large_orders(t: cf.TableExpr) -> cf.TableExpr:
    gross = t["quantity"] * t["unit_price"]
    enriched = t.with_columns(gross=gross, fee=cf.row.cast(gross, "float64") / 10.0)
    return enriched.filter(enriched["gross"] >= 20).select("order_id", "gross")


rows = cf.compute(data, large_orders)
assert rows.to_pylist() == [
    {"order_id": "A-100", "gross": 30},
    {"order_id": "A-102", "gross": 40},
]
```

The runnable example calls the same builder with its orders table. The result
contains:

```text
[{'order_id': 'A-100', 'gross': 30}, {'order_id': 'A-102', 'gross': 40}]
```

The [DataFusion quickstart notebook](../../examples/notebooks/datafusion_quickstart.ipynb)
uses the same inputs and applies the filter in a SQL stage.

`t["quantity"]` selects a column expression. Arithmetic and comparisons build
calculations, not formula strings. Compose boolean conditions with parenthesized
comparisons and `&`, `|`, `~`; Python `and`, `or`, `not`, and expression truth
checks are invalid. Use `cf.lit` for a standalone literal and `identical()`
for structural identity.

`with_columns` accepts keyword expressions or an ordered mapping;
`select` takes literal existing column names followed by named expressions;
`filter` takes a boolean expression. Each returns a new declaration and leaves
its inputs unchanged. Read a derived column from the returned table, as the
filter above does. Expressions within one `with_columns` call share its input.

Column names are append-only. Neither `with_columns` nor named `select`
expressions replace existing columns, and duplicate output names fail. Use a
new name for a derived value. The schema/name and row-lineage rules are in the
[Python reference](python-api.md#table-expressions-and-names).

Types stay strict: integer arithmetic does not automatically become floating
arithmetic. The fee above uses `cf.row.cast(gross, "float64") / 10.0` explicitly.
Supported field types, field nullability, and order come from Arrow; unsupported
schemas fail with the input field path. Rename fields outside the portable
identifier rule `[A-Za-z_][A-Za-z0-9_]*` before passing data to the expression API.

## Compose SQL and Python pipelines

`expression.pipe(function, /, *args, **kwargs)` passes the declaration as the
first argument to an ordinary synchronous function. It works on tables and
columns, preserves the function's return type, and can return a `Program` for
branching. The function runs once during construction; it is not a per-row or
per-batch callback and is never serialized. Async functions are rejected.

`TableExpr.sql(query)` adds a read-only DataFusion SQL stage using the alias
`input`. It returns a table declaration, so column expressions and reusable
functions can follow it without collecting intermediate tables.

The following calculation uses the same pipeline functions as
[32_sql_expression_pipeline.py](../../examples/32_sql_expression_pipeline.py).
Here `compute` returns the discounted orders directly. The runnable example
collects them as a named `Program` output and checks the streaming result.

```python
"""Reuse table and column pipelines around a native SQL stage."""

from __future__ import annotations

import pyarrow as pa

import calc_flow as cf


def add_gross(t: cf.TableExpr) -> cf.TableExpr:
    return t.with_columns(gross=cf.row.cast(t["quantity"], "float64") * t["price"])


def discounted(t: cf.TableExpr, rate: float) -> cf.TableExpr:
    return t.select("order_id", net=t["gross"] * (1.0 - rate))


def pipeline(t: cf.TableExpr) -> cf.TableExpr:
    return (
        t.pipe(add_gross)
        .sql("SELECT order_id, gross FROM input WHERE gross >= 20 ORDER BY order_id")
        .pipe(discounted, rate=0.1)
    )


def main() -> None:
    orders = pa.table(
        {
            "order_id": [1, 2, 3],
            "quantity": [2, 1, 3],
            "price": [10.0, 5.0, 10.0],
        }
    )
    result = cf.compute(orders, pipeline)
    expected = {"order_id": [1, 3], "net": [18.0, 27.0]}
    if result.to_pydict() != expected:
        raise RuntimeError(result.to_pydict())
    print(result.to_pydict())


if __name__ == "__main__":
    main()
```

The pipeline calculates gross amounts with Python operators, filters with SQL,
and calculates discounted values with another Python function. The result is
`{"order_id": [1, 3], "net": [18.0, 27.0]}`. DataFusion plans the SQL output
schema from the declared input schemas; it does not execute data during
construction. Collection executes the entire graph in the native runtime.

SQL creates its own row lineage and does not inherit temporal ordering.
Row-local transformations after SQL are supported. Compute rolling features
before SQL, as in the [streaming pipeline](streaming-guide.md#first-python-continuous-job).
A deterministic single-input row-local SQL result can feed a fixed UTC event
window when the time column is passed through or renamed. See
[finite event windows](relational-frontends.md#fixed-utc-event-windows). SQL results
cannot become standalone array Program outputs. See the
[SQL composition contract](expressions.md#sql-composition) for exact boundaries.

## Reusable programs and named outputs

Declare a table once from an Arrow schema, then name several output tables.
Continue with the `data` orders table above:

```python
t = cf.table_input("orders", schema=data.schema)
gross = t["quantity"] * t["unit_price"]
program = cf.Program(
    "orders",
    mode="batch",
    outputs={
        "totals": t.select("order_id", gross=gross),
        "quantities": t.select("order_id", "quantity"),
    },
)
tables = program.collect({"orders": data})
assert list(tables) == ["totals", "quantities"]
assert tables["totals"]["gross"].to_pylist() == [30, 12, 40]
```

Omitted `Program.inputs` are discovered from the outputs. Input mappings use
those declared names; output mappings retain logical names and insertion order.
For a single output, `TableExpr.collect(data)` accepts a table directly when
there is exactly one table root. Multiple roots require a mapping.
`Program.collect` always requires a mapping. The same methods accept table
`Batch` and Arrow `RecordBatch` inputs.

Repeated calls on the same `Runtime` can reuse a
[compiled graph](python-api.md#reusable-programs-and-collection).
Each call uses its own inputs and starts with empty rolling history. It leaves
explicitly compiled plans untouched. For owned plan state, snapshot/restore/reset,
node timings, or DataFusion metrics, use `program.compile_batch(runtime)` and
the explicit execution APIs in the [Python reference](../python-api.md).

## Financial expressions

Reusable Python functions can compose rolling formulas and named results.
Declare ordering on `cf.table_input`, then collect from the returned expression:

```python
quote_schema = pa.schema(
    [
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("price", pa.float64(), nullable=False),
    ]
)
quotes = pa.table(
    {
        "symbol": ["AAA", "AAA", "AAA"],
        "ts": [1_000_000, 2_000_000, 3_000_000],
        "price": [100.0, 102.0, 101.0],
    },
    schema=quote_schema,
)


def signals(q: cf.TableExpr) -> cf.TableExpr:
    price = q["price"]
    momentum = price / cf.ts.lag(price) - 1.0
    mean = cf.ts.mean(price, window=cf.rows(3))
    return q.select("symbol", "ts", momentum=momentum, mean_price=mean)


source = cf.table_input(
    "quotes",
    schema=quotes.schema,
    entity_by=("symbol",),
    event_time="ts",
    sequence_by=("ts",),
)
result = signals(source).collect(quotes)
```

Rolling needs non-empty entity and sequence keys plus non-null
`timestamp[us, UTC]` event time. Arrow's ordinary inferred timestamp fields are
nullable even when all values are present; declare `nullable=False` in the schema.
The `price` field and its divisors here are floating-point. Null/warm-up and
ordering rules remain those of the native rolling operators.

Collection accepts optional `runtime` and `options` arguments, and
`collect_async` provides the awaited form. See the
[temporal execution contract](python-api.md#temporal-ordering).

[Example 09](../../examples/09_symbolic_financial_features.py) extends this pattern
with reusable mappings for returns, Bollinger bands, RSI, EMA/MACD, and
cross-section statistics. See [expression workflows](../symbolic-workflows.md).

### Grouped cross sections

For exact timestamps and one Utf8 partition such as industry, batch
execution can keep flat Arrow columns intact. This requires a single Utf8
entity key, a UInt64 sequence key, Float64 operands, and rows already ordered
by timestamp, entity and sequence across all input batches. Within a timestamp
the engine groups by partition and preserves the original identity order.
It only gathers columns when that grouping changes the order. Duplicate row
identities still fail validation, even across different industries. Other
input shapes keep the general grouping path.

### Native RSI and ATR

`cf.ts.rsi(price, period=14)` and
`cf.ts.atr(high, low, close, period=14)` declare native Wilder indicators.
Operands must be float32/float64 columns with the same row lineage and temporal
ordering. Both return nullable float64. For the ordered `source` above:

```python
indicators = source.select(
    "symbol",
    "ts",
    rsi=cf.ts.rsi(source["price"], period=2),
)
assert indicators.collect(quotes)["rsi"].to_pylist() == [None, None, 100.0 / 1.5]
```

Each segment needs one initial price/close followed by `period` valid
differences/true ranges before its first result. Subsequent values use Wilder
smoothing. Null or valid NaN resets the complete segment. Infinity is an error;
ATR also rejects finite high values below low, including when another operand
is missing. Finite arithmetic overflow fails the calculation. A flat RSI
segment produces 50. These rules also apply to the eager functions in
`calc_flow.array` and to owned Rust states; see the
[numerical contract](../array-engine/rust-api.md#native-rsi-and-atr).

Table collection uses the same entity order and indicator transitions as
[continuous streams](streaming-guide.md#native-table-indicators).
The [Rust Table example](../../crates/calc-flow/examples/native_table_indicators.rs)
combines RSI, ATR and lag in one native operator.

Rust callers can set `RollingOperator::set_state_budget` before compiling a
finite plan. Indicator/numeric slab nodes use the standard state-table charge.
For an indicator node still on the legacy mixed-family path, `max_bytes` bounds
its participating peak: state, isolated candidates, prepared output, scratch and
live checkpoint storage. `max_rows` keeps its retained-row meaning. An old-only
operator keeps its existing retained-state accounting, including when explicitly
using layout 5. Both default counters are 9,007,199,254,740,991; no smaller
implicit byte cap or Python/project rolling-budget option is added. This logical
charge is separate from process RSS, DataFusion pools and application-owned
results. Retained footprints count observable buffer storage and identifiable
Array/container descriptors; private immutable Buffer owner control blocks are
excluded. Construction reservations may conservatively include that overhead.
Pure accounting owner-key/reservation indexes are not recursively charged;
they may only reference already funded owners and numeric charges. This
excludes no computational or payload containers and does not shorten their
funded lifetime when ownership moves into a lease.

### Complete MACD

`ts.macd_components(price, fast_span=12, slow_span=26, signal_span=9,
min_periods=1, signal_min_periods=1)` returns `MacdOutputs` with `line`,
`signal` and `histogram` column references. Select any subset or aliases; one
shared native recurrence advances per ordered entity row. Signed/unsigned
8–64-bit integers and float32/float64 use the existing float64 EWMA conversion.
The fast span must be less than slow; all counts are positive u64 values and
both minima may exceed spans. A missing price can carry the line, which still
updates the signal. The declaration uses layout 6; supported indicator/numeric
stages persist layout-7 state-table recurrence columns. See
[component ownership](expressions.md#macd-components) and the
[Python example](../../examples/native_macd.py).

## Async execution and deadlines

Run [05_async_execution.py](../../examples/05_async_execution.py):

```bash
uv run --no-sync python examples/05_async_execution.py
```

The example awaits `cf.compute_async`, starts an asyncio heartbeat, passes
request settings and an aware deadline through `cf.ExecutionOptions`, and checks
totals `[3, 7]`. `TableExpr.collect_async` and `Program.collect_async` use the
same native execution bridge. Blocking `compute` and `collect` reject an active
event loop. Builders remain synchronous and execute once when the API is called.

Async calls copy input mappings and capture `Batch` references before execution.
Arrow buffers remain shared; keep the underlying storage read-only until the
awaited execution completes. No table-content deep copy is promised. Arrow
schema/field metadata are omitted from the internal execution schema only;
caller objects and metadata, including `Batch.metadata`, remain intact.
This normalization also preserves row counts when an Arrow input has zero
columns; see [input metadata and row counts](python-api.md#compute-arrow-data).

Options copy caller settings and normalize aware deadlines to UTC. Deadlines
are cooperative; cancellation waits for native work and cleanup to settle.
See the [full cancellation contract](../python-api.md#async-execution).

## Named inputs and SQL joins

Run [02_sql_join.py](../../examples/02_sql_join.py):

```bash
uv run --no-sync python examples/02_sql_join.py
```

`cf.sql(query, /, **tables)` binds SQL aliases to explicit `TableExpr`
declarations. The example binds SQL names `o` and `f` to the logical inputs
`orders` and `fees`, joins on `order_id`, and subtracts each fee from the amount.
It then uses `pipe` and a column expression to double the SQL result. Collection
binds Arrow data by the logical names `orders` and `fees`; no `Batch`, explicit
plan, or handwritten SQL result schema is needed. The final `doubled` values
are `[140, 216, 72]` for order IDs `[1, 2, 3]`.

SQL aliases are local to the query, and Calc Flow never looks them up in caller
globals. Multiple aliases are supported in batch mode. A streaming SQL node
accepts one alias or the
[exact-schema UNION ALL subset](relational-frontends.md#same-schema-union).
Other multi-alias SQL remains batch-only; use the
[bounded stream join](streaming-guide.md#bounded-event-time-join)
for stateful matching between streams.

A SQL node accepts one read-only `SELECT` or CTE. DDL, DML, utility commands,
and multiple statements fail validation. Table calculation uses DataFusion;
there is no table backend selector.

## Registered scalar functions

Run [03_registered_udf.py](../../examples/03_registered_udf.py):

```bash
uv run --no-sync python examples/03_registered_udf.py
```

The example registers `double_amount` on a `Runtime`, declaring provider
`python`, version `1`, exact `int64` input/output types, and `immutable`
volatility. The callback receives an Arrow array and uses `pyarrow.compute`
to return a vectorized result. The node explicitly selects
`("python", "double_amount", "1")`, then compiles with that runtime.
Amounts `[100, 250, 400]` produce totals `[200, 500, 800]`.

Registration installs trusted application code. The project stores only the
function identity; loading a project requires registering the same function
before compiling. See [projects and persistence](../projects-guide.md).

Use explicit graph connections and formula strings for registered UDF calls
and graph/provider operations outside the expression catalog. They execute in the same Rust
runtime. For diagnostics and tuning, see
[SQL performance controls](sql-datafusion-performance.md).

Next: [arrays and matrices](../array-engine/guide.md).
