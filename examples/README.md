# Calc Flow examples

The 37 numbered Python examples have [Rust counterparts](../crates/calc-flow/examples/README.md)
with matching filename stems, from `01_datafusion_pipeline` to `37_stream_session`.
Additional runnable examples use descriptive names for native arrays and
[finite and bounded relations](#finite-and-bounded-relations).

Start with the [documentation overview](../docs/introduction.md) and
[installation guide](../docs/getting-started.md). Start with Python expressions
in 01, SQL composition in `32_sql_expression_pipeline.py`, and streams in
`33_streaming_pipeline.py` and `34_streaming_outputs.py`. Continue to 05 for
async batch execution, 09 for financial features, and 14 for project export.
These programs use the internal Rust runtime and check observable results;
explicit graph, provider, and native-extension examples cover advanced integrations.
Each Python program is standalone. The [learning paths](../docs/examples.md)
group them by task.

Use synchronous `compute()` and `collect()` for complete inputs. For local
incremental input, [37_stream_session.py](37_stream_session.py) uses synchronous
session calls. The async examples cover event-loop integration, streaming
iterators, and connector lifecycle coordination.

Use [native_websocket_ndjson.py](native_websocket_ndjson.py) with the
[fixed-schema WebSocket and NDJSON pipe project guide](../docs/table-engine/connectors/native-websocket-ndjson.md)
to run a native transport pipeline on Linux.

[`native_matrices.py`](native_matrices.py) demonstrates packed rank-2 multiplication,
axis means, reshape and transpose using only Arrow and the native core.

[`native_macd.py`](native_macd.py) computes the three immutable MACD owners,
including signal updates carried through missing prices; its
[Rust counterpart](../crates/calc-flow/examples/native_macd.rs) also demonstrates
owned state reset. Table composition uses `ts.macd_components` and the same
shared recurrence.

[`native_arrays.py`](native_arrays.py) demonstrates Arrow imports, native row-window
means, explicit scalar broadcasting, Boolean selection and scalar reduction.
It requires no NumPy/JAX provider or optional array backend. Run it with
`uv run --no-sync python examples/native_arrays.py` after installing the package.

[`native_prepared_graph.py`](native_prepared_graph.py) binds two sets of prices
to the same prepared plan. It checks shared Arrow values for a pass-through
output, a Float64 band and Int32 maximum indices.

## Notebook

Open the [DataFusion quickstart](notebooks/datafusion_quickstart.ipynb) in
Jupyter with `calc-flow-python==2026.12.17` installed in that kernel's
environment. It calculates gross order totals, filters them with SQL, and
collects a named output from a reusable `Program`. It uses top-level `await`
in the running IPython event loop. The synchronous script counterpart is
[01_datafusion_pipeline.py](01_datafusion_pipeline.py).

[batch_parquet.py](batch_parquet.py) uses the default wheel to read, filter,
collect, and publish a local Parquet file through a finite project. See the
[batch file guide](../docs/table-engine/connectors/file.md#batch-parquet).

## Prepare and run

From a checkout with `calc-flow-python` built and installed, run one program:

```bash
uv run --no-sync python examples/01_datafusion_pipeline.py
```

Run the default example inventory in both languages or choose a language:

```bash
uv run --no-sync python scripts/run_examples.py
uv run --no-sync python scripts/run_examples.py --surface python
uv run --no-sync python scripts/run_examples.py --surface rust
```

The runner includes the numbered programs, the paired examples below, and three
additional Rust demonstrations. Run other named programs directly. These
commands work in Bash and PowerShell. The runner defaults JAX to CPU when
`JAX_PLATFORMS` is unset.
Examples 06, 07, and 11 require NumPy. Example 07 prints a skip when optional
JAX is unavailable.
The `dev` extra installs both providers. For individual application installs,
use `calc-flow-python[numpy]` or `calc-flow-python[jax]` as needed.

The runner uses the same small inputs for Python and Rust examples 30 and 31:
30 business flows, 2 accounts, 3 stocks, batches of 4, and 9 quotes for 31.
Direct execution keeps their original defaults. Both languages print the final
table and `total elapsed: ... s`, measured before printing and excluding the
Rust build. Actual durations depend on the run.

The [source installation](../docs/getting-started.md#build-and-install-from-source)
builds wheels. An editable developer environment can instead use
`uv sync --extra dev` and `uv run maturin develop`; avoid leaving a generated
`_native*.so` in the source tree when preparing release artifacts.
`--no-sync` runs against the environment you prepared without replacing its
native installation.

Examples 04 and 08–12 use application-owned connectors, finite synthetic data,
and temporary checkpoint roots. Example 15 uses the native file connector;
these programs require no external service. The SQL/streaming pipeline examples
listed below also need no service. The twelve connector read/write examples in
[the connector inventory](#connector-readwrite-examples) require prepared
services and opt-in native connector features; the runner skips them unless
passed `--include-services`. Default wheels include the native file connector.
Follow [connector setup](../docs/table-engine/connectors/README.md) to build additional native
features and prepare both source data and empty sink destinations before
running them directly or enabling that flag. Example 14 also uses a temporary
directory. For a constrained checkout, set `TMPDIR` on Linux or `TEMP` and `TMP` on Windows to
an existing writable directory under `target/` before running.

On Windows, checkpoint segment paths can exceed the traditional 260-character
limit. Use an extended-length absolute temporary path so Python can also clean
up those directories when system-wide long-path support is disabled:

```powershell
New-Item -ItemType Directory -Path target/tmp -Force | Out-Null
$exampleTempPath = (Resolve-Path -LiteralPath target/tmp).Path
$exampleSavedTemp = $env:TEMP
$exampleSavedTmp = $env:TMP
try {
    $env:TEMP = '\\?\' + $exampleTempPath
    $env:TMP = $env:TEMP
    uv run --no-sync python scripts/run_examples.py --surface python
} finally {
    $env:TEMP = $exampleSavedTemp
    $env:TMP = $exampleSavedTmp
}
```

## Paired batch and streaming examples

The [SQL](sql) and [streaming](streaming) directories share Arrow fixtures
and verify their results. The SQL directory shows finite batch collection,
including both DataFrame and SQL declarations. Run either member of a pair
from the repository root. The streaming examples drain through EOF. Grouped
totals checks every cumulative snapshot, while the other cases check the
collected result after the stream finishes.

```bash
uv run --no-sync python -m examples.sql.order_totals
uv run --no-sync python -m examples.streaming.order_totals
cargo run -p calc-flow --example sql_order_totals
cargo run -p calc-flow --example streaming_order_totals
```

- `order_totals` filters orders and projects net amounts with a nullable price.
- `grouped_totals` checks cumulative stream snapshots against batch prefixes.
- `tumbling_window` compares fixed UTC boundaries, null-aware aggregates, and EOF finalization.
- `union_all` checks the schema and compares rows with duplicates and nulls.
- `asof_join` checks backward matching, a sequence tie-break, and an unmatched row.

For lifecycle-specific examples, see [02 SQL join](02_sql_join.py) and
[37 stream session](37_stream_session.py).

## Python inventory

1. [01_datafusion_pipeline.py](01_datafusion_pipeline.py) — calculate order
   gross amounts with `cf.compute`, project columns, and filter small orders.
   Checks orders `A-100` / `A-102` with gross values `30` / `40`, then collects
   reusable `totals` and `quantities` logical outputs.
   Guide: [batch calculations](../docs/table-engine/batch-guide.md).
2. [02_sql_join.py](02_sql_join.py) — bind SQL aliases `o` and `f` to named
   table inputs `orders` and `fees`, then compose a column transform with `pipe`.
   Checks `doubled=[140, 216, 72]` in order-ID order. Guide: [SQL joins](../docs/table-engine/batch-guide.md#named-inputs-and-sql-joins).
3. [03_registered_udf.py](03_registered_udf.py) — register and explicitly
   select a typed vectorized `double_amount` UDF. Checks totals
   `[200, 500, 800]`; prints registration metadata.
   Guide: [scalar functions](../docs/table-engine/batch-guide.md#registered-scalar-functions).
   With `--native`, stream nullable Int64 values through DataFusion SQL `abs`
   and check `[100, None, 0, 250]` without Python scalar UDF registration.
   See the [Int64 migration guide](../docs/table-engine/streaming-guide.md#migrate-a-checked-int64-absolute-value-callback).
4. [04_continuous_runtime.py](04_continuous_runtime.py) — start a runner and
   wait for completion synchronously. Its async source and sink callbacks use
   replay cursors and managed checkpoints. Checks lifecycle completion.
   Guide: [continuous streaming](../docs/table-engine/streaming-guide.md).
5. [05_async_execution.py](05_async_execution.py) — await `cf.compute_async` alongside
   an asyncio heartbeat with settings and a deadline. Checks totals `[3, 7]`.
   Guide: [async execution](../docs/table-engine/batch-guide.md#async-execution-and-deadlines).
6. [06_numpy_array.py](06_numpy_array.py) — register NumPy and center an array
   with `x - mean(x)`. Checks `[-2.25, -1.25, 0.75, 2.75]`.
   Guide: [arrays](../docs/array-engine/guide.md#center-an-array).
7. [07_array_and_dataframe.py](07_array_and_dataframe.py) — multiply ordered
   Arrow columns by NumPy/JAX weights. Checks
   `[[6.0, 10.0], [2.0, 12.0], [8.0, 10.0]]`, shape, backend, and input
   immutability under ordinary execution and `python -O`.
   Guide: [table matrices](../docs/array-engine/guide.md#multiply-table-columns-by-weights).
8. [08_streaming_recovery.py](08_streaming_recovery.py) — run a completed
   lineage again from its checkpoint. Checks that ended sources stay closed
   and final output is not duplicated.
   Guide: [recovery](../docs/table-engine/streaming-guide.md#checkpoints-and-recovery).
9. [09_symbolic_financial_features.py](09_symbolic_financial_features.py) —
   analyze and run momentum, Bollinger, RSI, EMA/MACD, and cross-section
   features composed by a reusable Python mapping function. Analyzes with a
   default runtime, prints explanation, and collects checked Arrow output.
   Guide: [financial features](../docs/table-engine/workflows.md#compose-and-run-financial-features).
10. [10_symbolic_streaming_recovery.py](10_symbolic_streaming_recovery.py) —
    checkpoint a two-stage rolling program mid-stream, cancel, and resume.
    Checks restored values and terminal recovery without duplicate output.
    Guide: [symbolic recovery](../docs/table-engine/workflows.md#run-continuously-and-recover).
11. [11_symbolic_static_matrix.py](11_symbolic_static_matrix.py) — reuse an
    immutable NumPy weight matrix in batch and stream modes. Checks parity,
    provider failure, and one-time static placement.
    Guide: [static matrices](../docs/array-engine/guide.md#reuse-static-weights-in-batch-and-stream-modes).
12. [12_symbolic_stream_join.py](12_symbolic_stream_join.py) — match ordered
    authorization and payment streams with explicit time/state bounds. Checks
    results across independent batch segmentations.
    Guide: [symbolic joins](../docs/table-engine/workflows.md#join-two-symbolic-streams).
13. [13_symbolic_relational_dag.py](13_symbolic_relational_dag.py) — feed an
    ordered authorization/payment join into a settlement join. Checks nested
    join results.
    Guide: [symbolic joins](../docs/table-engine/workflows.md#join-two-symbolic-streams).
14. [14_project_persistence.py](14_project_persistence.py) — round-trip a
    `Program.to_project()` document through JSON, YAML, and a local file store
    using blocking methods. Execute its physical `input`/`output` bindings
    after reload. Checks
    totals `[3, 7]` and unchanged program declarations.
    Guide: [project persistence](../docs/projects-guide.md).
### Connector read/write examples

All thirteen scripts use `cf.table_input`, a reusable `order_totals` function
with `pipe`, overloaded arithmetic/comparisons, and
`with_columns` → `filter` → `select`. They export with
`Program.to_project()` on a stream-mode program, then supply the native connector and
managed-job settings. Each connector page below has feature flags, service
preparation, environment variables, complete run commands, and delivery limits.

| Connector and setup                                                | Read example                                               | Write example                                  |
|--------------------------------------------------------------------|------------------------------------------------------------|------------------------------------------------|
| [File](../docs/table-engine/connectors/file.md)                    | [15_file_source.py](15_file_source.py)                     | Same script: Parquet sink                      |
| [Kafka](../docs/table-engine/connectors/kafka.md)                  | [16_kafka_source.py](16_kafka_source.py)                   | [22_kafka_sink.py](22_kafka_sink.py)           |
| [Kafka](../docs/table-engine/connectors/kafka.md) (protobuf)       | [27_kafka_protobuf_source.py](27_kafka_protobuf_source.py) | Source-only format                             |
| [Kafka](../docs/table-engine/connectors/kafka.md) (custom decoder) | [28_kafka_custom_decoder.py](28_kafka_custom_decoder.py)   | Source-only format                             |
| [PostgreSQL](../docs/table-engine/connectors/postgresql.md)        | [17_postgresql_source.py](17_postgresql_source.py)         | [23_postgresql_sink.py](23_postgresql_sink.py) |
| [MySQL](../docs/table-engine/connectors/mysql.md)                  | [18_mysql_source.py](18_mysql_source.py)                   | [24_mysql_sink.py](24_mysql_sink.py)           |
| [ClickHouse](../docs/table-engine/connectors/clickhouse.md)        | [19_clickhouse_source.py](19_clickhouse_source.py)         | [25_clickhouse_sink.py](25_clickhouse_sink.py) |
| [HTTP](../docs/table-engine/connectors/http.md)                    | [20_http_source.py](20_http_source.py)                     | Source-only connector                          |
| [WebSocket](../docs/table-engine/connectors/websocket.md)          | [21_websocket_source.py](21_websocket_source.py)           | Source-only connector                          |

`15_file_source.py` creates CSV, JSON Lines, and Parquet inputs and checks
Parquet totals `[20.0, 60.0]` with exactly-once delivery for each format. It
requires no external service and removes its sample files and checkpoints.

The eight other source scripts read two prepared orders and check the
same Parquet totals, sorted by ID. Kafka consumes an assigned partition, once
per JSON payload, once per protobuf payload decoded through
`examples/data/orders.proto`'s descriptor set, and once per pipe-delimited
payload decoded by a Python-registered decoder; PostgreSQL and MySQL read
bounded transaction snapshots; ClickHouse uses a frozen schema and composite
cursor; HTTP polls with conditional requests; WebSocket uses blocking
backpressure. Each prints its effective delivery status.

The four `*_sink.py` scripts generate three temporary Parquet input rows,
filter a zero-quantity order, and deliver `(id, total) = (1, 20.0), (2, 60.0)`.
Each checks two delivered rows and its effective guarantee: exactly once for
Kafka, at least once for PostgreSQL/MySQL append and ClickHouse. Use the
connector page's readback command to verify the remote values.

Every connector script runs independently with a 60-second deadline and cleans
up jobs and local files/checkpoints on exit. Remote writes remain in their
target tables or topics. Use empty, dedicated demo destinations: rerunning
PostgreSQL/MySQL append hits duplicate primary keys; Kafka/ClickHouse append
more data. The setup pages explain how to recreate disposable services.
Temporary checkpoint lineages do not demonstrate durable restart recovery.

### SQL and streaming pipelines

Examples 32–37 run without external services and are included in the default
example runner.

- [32_sql_expression_pipeline.py](32_sql_expression_pipeline.py) — compose
  reusable functions with `pipe`, SQL filtering, and column arithmetic.
  `for_mode("stream")` preserves the declaration fingerprint. The batch and
  stream results contain `order_id=[1, 3]` and `net=[18.0, 27.0]`.
  A second Program feeds full aggregate snapshots into a replacement aggregate.
  It declares `latest_relation` updates, supplies `sql_replacement_state_budget`,
  and checks `value=1` followed by `value=6`.
  Guides: [SQL pipelines](../docs/table-engine/batch-guide.md#compose-sql-and-python-pipelines)
  and [replacement aggregates](../docs/table-engine/streaming-guide.md#restricted-replacement-aggregates).
- [33_streaming_pipeline.py](33_streaming_pipeline.py) — retain native delta
  and nested rolling-mean state across two input batches, followed by SQL.
  The source stays open while `async for` receives `delta=[None, 2.0, 3.0]` and
  `mean_delta=[None, 2.0, 2.5]`. Exiting `async with` cancels the waiting source
  and awaits job cleanup; the latest timestamp remains buffered.
  Guide: [first stream](../docs/table-engine/streaming-guide.md#first-python-continuous-job).
- [34_streaming_outputs.py](34_streaming_outputs.py) — branch a Program and
  consume independent `StreamOutput` events by name. Checks
  `double=[2, 4, 6]` and `large=[2, 3]` without assuming cross-output order.
  Guide: [named outputs](../docs/table-engine/streaming-guide.md#named-streaming-outputs).
- [35_stream_asof_join.py](35_stream_asof_join.py) — attach the latest quote
  within ten microseconds to each trade. Checks no output while both
  watermarks equal 105, then `quote__price=[10.2, None]` after they advance to
  122. Uses explicit source watermarks and runs without checkpoints; no external
  service or durable iterable replay is required.
  Guide: [bounded backward ASOF Join](../docs/table-engine/asof-join-guide.md).

- [26_late_side_output.py](26_late_side_output.py) — consume both ports of one
  rolling stage through one owned Program iterator. Explicit source watermarks
  route `normal=[20.0]` and `late=[10.0]`; checks remain active under `python -O`.
  Runs without external services or checkpoints and cleans up its job.
  Guide: [late-row routing](../docs/table-engine/streaming-guide.md#route-late-rows).

- [29_sql_stream_switch.py](29_sql_stream_switch.py) — declare the aggregate SQL
  once in a `mode="batch"` program and use `for_mode("stream")` for streaming.
  Call `execute()` in both modes.
  Batch SQL returns `total=6`; streaming emits cumulative snapshots `total=1`,
  then `total=6`. The default runs both and checks their final result.
  Guide: [SQL stream boundaries](../docs/table-engine/streaming-guide.md#stream-ownership-and-sql-boundaries).

- [30_streaming_stock_positions.py](30_streaming_stock_positions.py) — filter
  real trades, sign buy/sell quantities, then use SQL `GROUP BY account, stock`
  and `SUM(delta)` with the streaming engine's native incremental state.
  Prints only the final Arrow position table and total elapsed
  seconds, with no Python position cache or row conversion. Timing includes
  data preparation, execution, and cleanup. Defaults to 10,000,000 business-flow
  rows, 100 accounts, 100 stocks, and 1,000 rows per batch with no batch sleep.
  An Arrow template
  feeds batches lazily; 10,000 zero-quantity initialization rows are additional
  and also batched by 1,000.
  Override `--rows`, `--accounts`, `--stocks`, and `--batch-size` for smaller
  runs. No external service is needed.
  Guide and input fields: [stock account positions](../docs/table-engine/streaming-guide.md#stock-account-positions).

- [31_streaming_account_market_values.py](31_streaming_account_market_values.py)
  — consume trade and quote streams through one owning streaming Program.
  Keep cumulative account/stock positions and the price with the latest quote
  timestamp using compact SQL state. Once both relations are initialized,
  `snapshot_sql` joins the current snapshots and sums position times price per
  account after each update. Price-only updates can revalue holdings while both
  inputs stay open. The CLI drains every valuation and prints the final table.
  Defaults to 10,000,000 business-flow
  rows, 100 accounts, 100 stocks, and 10,000 quotes. Both streams use batches
  of 1,000 rows with no sleep; 10,000 zero-position seed rows are additional.
  The trade generator is shared with example 30 in
  [stock_account_data.py](stock_account_data.py).
  Prints only the final account-value table and total elapsed seconds,
  including data preparation, every live valuation, and stream cleanup.
  Override `--rows`, `--accounts`, `--stocks`, `--batch-size`, and `--quote-rows`
  for smaller runs. No external service is needed.
  Guide and execution boundaries: [account market values](../docs/table-engine/streaming-guide.md#account-market-values).

The [36_symbolic_event_window.py](36_symbolic_event_window.py)
example computes grouped one-minute trade count, volume, low, high, and
arithmetic average price. It checks native final output with explicit source
watermarks and a `price_range` branch sharing the same window declaration.
Guide: [symbolic event windows](../docs/table-engine/workflows.md#aggregate-event-time-windows).

- [37_stream_session.py](37_stream_session.py) — push two ordered quote batches
  through a two-row `cf.ts.mean` on the calling thread. An explicit watermark
  closes the first push at `mean_price=[10.0, 11.0]`. The second push returns an
  empty table, then `finish()` emits `[13.5]`. The durable variant checkpoints
  the same buffered quote at epoch 1 and restores it from a temporary managed
  v4 lineage. The restored session also emits `[13.5]` at `finish()`.
  Guide: [stream sessions](../docs/table-engine/python-api.md#stream-sessions).

## Finite and bounded relations

Run these named programs directly, such as
`uv run --no-sync python examples/finite_union.py`.

- [finite_union.py](finite_union.py) checks that DataFrame and SQL union
  preserve all five rows, including duplicates.
- [finite_inner_join.py](finite_inner_join.py) checks six matching pairs
  through both batch frontends.
- [finite_asof_join.py](finite_asof_join.py) checks typed tie ordering
  and preservation of an unmatched left row.
- [finite_event_window.py](finite_event_window.py) compares fixed UTC
  windows in batch and at stream EOF.
- [bounded_global_ordering.py](bounded_global_ordering.py) compares
  complete-history top-1 through both batch frontends.
- [bounded_global_distinct.py](bounded_global_distinct.py) checks bounded
  batch DISTINCT over repeated values and nulls.
- [bounded_analytic_over.py](bounded_analytic_over.py) checks row number,
  lag, and cumulative sum in Batch and Streaming.

## Rust counterparts

These programs are runtime implementation and extension references. Python is
the application API; the native examples retain explicit graph and trait usage.

Run a Rust example with `cargo run -p calc-flow --example NAME`:

- [expression_pipeline.rs](../crates/calc-flow/examples/expression_pipeline.rs)
  (`expression_pipeline`) calculates the introductory totals `[3, 7]`.
- [02_sql_join.rs](../crates/calc-flow/examples/02_sql_join.rs) (`02_sql_join`) uses the
  same order/fee dataset as Python 02, then doubles the net amounts and checks
  `[140, 216, 72]`.
- [04_continuous_runtime.rs](../crates/calc-flow/examples/04_continuous_runtime.rs)
  (`04_continuous_runtime`) demonstrates native source/sink traits and the owning
  job lifecycle.
- [windowed_streaming.rs](../crates/calc-flow/examples/windowed_streaming.rs)
  (`windowed_streaming`) checks deterministic one-minute window sums closed
  by a source watermark and end-of-input.

The connector crate also provides
[late_output_recovery.rs](../crates/calc-flow-connectors/examples/late_output_recovery.rs).
Run it with `cargo run -p calc-flow-connectors --example late_output_recovery`.
It uses the default `file` feature, a persisted immutable source trace with
exact seek cursors, and two independent `TransactionalParquetSink` instances.
It checks an empty late epoch, restores buffered rolling state from a durable
cut, and restarts the terminal lineage without reopening the source or changing
either committed directory. Both routes request and prove exactly-once delivery;
their commits do not promise simultaneous visibility across destinations.
The default run removes its temporary root after settling all jobs.
For separate-process recovery with a persistent root, follow the
[three-phase commands](../docs/table-engine/streaming-guide.md#run-the-file-recovery-example).
The user-example runner includes this native example too.

The [Rust inventory](../crates/calc-flow/examples/README.md) maps numbered and
named counterparts, with connector feature flags and smaller stock/account
inputs. Run schema export and generation tools directly. Schema generation
updates a tracked artifact.

## Reading results and adding examples

JAX matrix results remain on the selected backend: there is
no result-to-host round trip during operator execution. The example's later
`.tolist()` call transfers values for checking and printing, outside operator
execution. See [arrays and matrices](../docs/array-engine/guide.md) for usage and
[symbolic compiler design](../docs/symbolic-design.md) for copy boundaries.

Checks validate values and lifecycle behavior. Timings, IDs, diagnostic text,
and optional-provider output vary between runs. A program failure stops the
runner and preserves its exit code.

When adding an example, use the next `NN_description.py` name, keep it
standalone with a `main()` entry point, verify its expected behavior even under
Python optimization (`-O`), and avoid
mutating caller-owned inputs. Clean up any job and temporary resource. Document
its dependencies and expected result here, and link it from the relevant
function guide. Give its Rust counterpart the same `NN_description.rs` stem
and preserve the calculation's printed results and diagnostics. The runner
discovers numbered Python files automatically and uses the same stems for Rust.
Verify discovery with `python -m unittest scripts.test_run_examples`.
List examples requiring external services in `SERVICE_PYTHON_EXAMPLES` in
the runner so they require `--include-services`, and add their setup to
[the connector instructions](../docs/table-engine/connectors/README.md).
