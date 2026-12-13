# Example learning paths

The [paired examples](../examples/README.md#paired-batch-and-streaming-examples)
run the same inputs through finite collection and streaming. They use
DataFrame or SQL declarations to check projection and filtering, grouped
snapshots, fixed windows, UNION ALL, and backward ASOF.

[Documentation](README.md) / 1. First programs

The runnable inventory, commands, dependencies, and expected results live in
[examples/README.md](../examples/README.md). Choose a path below after
[installation](getting-started.md). Each Python example runs independently.
The [Rust inventory](../crates/calc-flow/examples/README.md) maps numbered and
named Python examples to their native equivalents.

## Calculate a finite dataset

Read the [batch guide](table-engine/batch-guide.md) while running 01 and 09 to compose and
filter order expressions with `cf.compute`, collect named outputs, and build
reusable financial features. The
[DataFusion quickstart notebook](../examples/notebooks/datafusion_quickstart.ipynb)
uses the same order data with a SQL stage. Run
[05_async_execution.py](../examples/05_async_execution.py) for a calculation
that runs alongside other asyncio tasks.
Continue to [example 14](../examples/14_project_persistence.py) to export a
`Program` and reload its native graph through JSON/YAML and the file store.

Run [02_sql_join.py](../examples/02_sql_join.py) for named `cf.sql` aliases
and a following column expression, then
[32_sql_expression_pipeline.py](../examples/32_sql_expression_pipeline.py)
for reusable `pipe` functions around SQL. The checked final values are
`doubled=[140, 216, 72]` and `net=[18.0, 27.0]`, respectively.
Example 32 also runs a
[replacement aggregate](table-engine/streaming-guide.md#restricted-replacement-aggregates)
with an explicit state budget and checks successive results of 1 and 6.
Example 03 covers explicit typed UDF registration. Runtime contributors can pair
Rust's `01_datafusion_pipeline` with `02_sql_join` for the same order datasets and
results as Python 01 and 02. The additional `expression_pipeline` keeps the
small `[3, 7]` addition from the introduction.

Run [29_sql_stream_switch.py](../examples/29_sql_stream_switch.py) to compare
batch SQL and cumulative streaming for the same declaration. Build a batch
`Program` with `mode="batch"`, derive the stream wrapper with
`for_mode("stream")`, and call `execute()` in each mode. The final `total=6`
matches in both modes.

## Calculate with arrays

Read the [array guide](array-engine/guide.md) while running 06 → 07 → 11: center a
NumPy array, multiply Arrow columns by NumPy/JAX weights, then reuse static
weights in a symbolic batch or continuous program.
For built-in native arrays, run [native_arrays.py](../examples/native_arrays.py),
[native_matrices.py](../examples/native_matrices.py), and
[native_macd.py](../examples/native_macd.py). They cover synchronous array
operations, packed matrices, and the shared MACD recurrence.
Run [native_prepared_graph.py](../examples/native_prepared_graph.py) for graph
reuse, typed multi-output indicators and an Arrow buffer identity check.

## Consume a stateful pipeline

Run [37_stream_session.py](../examples/37_stream_session.py) when you push
batches synchronously from your own code. It pushes ordered rows through a
two-row rolling mean, uses an explicit watermark to close the first push, and
calls `finish()` for the last row. It then checkpoints a durable session at
epoch 1, reopens it, and checks that `finish()` returns the same buffered
quote's mean of 13.5. See [stream sessions](table-engine/python-api.md#stream-sessions)
for setup and ownership.

Read the [first-stream tutorial](table-engine/streaming-guide.md#first-python-continuous-job)
while running [33_streaming_pipeline.py](../examples/33_streaming_pipeline.py).
It composes a price delta, a mean of that delta, and SQL projection, using one
native job across input batches. Its source stays open while the first three
rows arrive, and context exit closes the waiting source. Continue with
[34_streaming_outputs.py](../examples/34_streaming_outputs.py) to branch a
Program and consume named events. Both use `async with` and `async for`, require
no external service, and run without checkpoint storage.

Event-time iterables default to nondecreasing arrival times and native watermarks.
Use an explicit [watermark policy](table-engine/streaming-guide.md#watermark-policies) for
disorder or source-provided progress. Async iterables have no replay; use explicit
sinks and a stable checkpoint root for durable recovery.

Run [03_registered_udf.py](../examples/03_registered_udf.py) with `--native`
to migrate a checked Int64 absolute-value callback to a DataFusion SQL
projection in an owned stream. It checks `magnitude=[100, None, 0, 250]`
without Python scalar UDF registration. See the
[Int64 migration guide](table-engine/streaming-guide.md#migrate-a-checked-int64-absolute-value-callback).

Run [26_late_side_output.py](../examples/26_late_side_output.py) for paired
normal/late outputs of one rolling stage. A single Program iterator checks
`normal=[20.0]` and `late=[10.0]` using explicit source watermarks; the
checks also run under `python -O`. Read
[late-row routing](table-engine/streaming-guide.md#route-late-rows) for schemas, physical
bindings, and the separate durable-recovery contract.

## Operate a recoverable stream

Read the [streaming guide](table-engine/streaming-guide.md) while running 04 → 08 → 10:
own a source/sink lifecycle, recover a completed stream, then restore a
multi-stage rolling calculation from a checkpoint taken during processing.
Examples 04 and 08 use blocking runner calls. Example 10 coordinates a
checkpoint and restart while its source is still active.
For runtime contributors, Rust's `04_continuous_runtime` and `windowed_streaming` demonstrate the native
traits and watermark-driven tumbling windows.

The native [late-output file recovery example](../crates/calc-flow-connectors/examples/late_output_recovery.rs)
checks both output directories across an empty late epoch, a durable cut, and
terminal restart. Its [three-phase commands](table-engine/streaming-guide.md#run-the-file-recovery-example)
use the same new persistent root across separate processes.

Those examples use local application-owned connectors and temporary state
directories. To connect a native transport, follow the path below.

## Read and write through connectors

For a finite local query, [batch_parquet.py](../examples/batch_parquet.py)
binds a Parquet source to a batch `Program`, collects an Arrow table and uses
its exported project to publish Parquet from Rust. The
[file guide](table-engine/connectors/file.md#batch-parquet) covers the
publication and restart contract.

Start with [15_file_source.py](../examples/15_file_source.py): read CSV, JSON
Lines, and Parquet, compose order totals with `pipe` and Python operators,
filter rows, then write and verify Parquet results. No external service is
needed; the default wheel includes the file connector.

The [numbered connector examples](../examples/README.md#connector-readwrite-examples)
read from Kafka, PostgreSQL, MySQL, ClickHouse, HTTP, and WebSocket.
Kafka also has protobuf and custom-decoder source examples. For managed
project bindings, see [S3 Parquet](table-engine/connectors/s3.md),
[JetStream](table-engine/connectors/jetstream.md), and
[MySQL binlog CDC](table-engine/connectors/mysql.md#managed-binlog-cdc).
The [connector overview](table-engine/connectors/README.md) lists native
build features and links to setup instructions.

The [fixed-schema WebSocket to NDJSON example](table-engine/connectors/native-websocket-ndjson.md)
uses a data-only project with an exact source schema and an output pipe on
Linux.

Source examples verify Parquet totals `[20.0, 60.0]`. Run
[22_kafka_sink.py](../examples/22_kafka_sink.py),
[23_postgresql_sink.py](../examples/23_postgresql_sink.py),
[24_mysql_sink.py](../examples/24_mysql_sink.py), or
[25_clickhouse_sink.py](../examples/25_clickhouse_sink.py) to write filtered
order totals `(1, 20.0), (2, 60.0)` from temporary Parquet input to an empty
remote destination. The guide for each transport includes a readback command.

These standalone examples declare the calculation with `cf.table_input`,
`cf.Program`, and reusable Python functions, export a stream project, and
supply explicit transport/lifecycle settings. They use temporary checkpoints,
so rerunning starts a new lineage and remote writes remain. Follow the
connector guide's delivery and repeat-run limits. Python and Rust counterparts
share unique numbers 01–37; the SQL and streaming pipeline examples use 32–37.

## Compose financial and relational calculations

Read [expression workflows](symbolic-workflows.md) while running 09 → 10 → 11
for financial features, recovery, and matrices. Run 12 → 13 for a bounded
two-stream match followed by an ordered nested join. Consult the
[expression API](symbolic-api.md) for declaration and ordering requirements.

Run [35_stream_asof_join.py](../examples/35_stream_asof_join.py) for each
trade's latest eligible historical quote. It checks that equal watermarks do
not emit, then produces one matched price and one null after progress. Read the
[ASOF guide](table-engine/asof-join-guide.md) for strict types, tie ordering, and delivery limits.

## Compare finite and bounded execution

The [named relational examples](../examples/README.md#finite-and-bounded-relations)
cover union, inner join, backward ASOF, fixed event windows, bounded ordering,
DISTINCT, and analytic OVER. Start with
[finite_union.py](../examples/finite_union.py) for DataFrame and SQL parity
across Batch and Streaming, then run
[bounded_analytic_over.py](../examples/bounded_analytic_over.py) to compare
complete finite input with one final result at stream EOF.

Next: [batch calculations](table-engine/batch-guide.md).
