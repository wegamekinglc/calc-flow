# Connector overview

[Table engine](../README.md) / [Streaming engine](../streaming-engine.md)

Use [batch bindings](../projects.md#batch-projects-and-connector-bindings)
to collect a finite result or publish a local Parquet file. Use stream
bindings for continuous input, checkpoint recovery, and external delivery.
Each guide describes the available directions, setup, and limits.

| Connector                          | Native Python feature               | Read guide or example                                                        | Write guide or example                                                  |
|------------------------------------|-------------------------------------|------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [File](file.md)                    | `connector-file` (default)          | [15_file_source.py](../../../examples/15_file_source.py)                     | [15_file_source.py](../../../examples/15_file_source.py) (Parquet sink) |
| [S3](s3.md)                        | `connector-s3`                      | [Pinned object](s3.md#bind-a-version)                                        | [Stream publication](s3.md#transactional-parquet-output)                |
| [MySQL CDC](mysql.md)              | `connector-mysql-cdc`               | [Managed source](mysql.md#managed-binlog-cdc)                                | Source only                                                             |
| [Kafka](kafka.md)                  | `connector-kafka`                   | [16_kafka_source.py](../../../examples/16_kafka_source.py)                   | [22_kafka_sink.py](../../../examples/22_kafka_sink.py)                  |
| [Kafka](kafka.md) (protobuf)       | `connector-kafka`                   | [27_kafka_protobuf_source.py](../../../examples/27_kafka_protobuf_source.py) | Source-only format                                                      |
| [Kafka](kafka.md) (custom decoder) | `connector-kafka`                   | [28_kafka_custom_decoder.py](../../../examples/28_kafka_custom_decoder.py)   | Source-only format                                                      |
| [JetStream](jetstream.md)          | `connector-jetstream`               | [Managed project binding](jetstream.md)                                      | Source connector                                                        |
| [PostgreSQL](postgresql.md)        | `connector-postgresql`              | [17_postgresql_source.py](../../../examples/17_postgresql_source.py)         | [23_postgresql_sink.py](../../../examples/23_postgresql_sink.py)        |
| [MySQL](mysql.md)                  | `connector-mysql`                   | [18_mysql_source.py](../../../examples/18_mysql_source.py)                   | [24_mysql_sink.py](../../../examples/24_mysql_sink.py)                  |
| [ClickHouse](clickhouse.md)        | `connector-clickhouse`              | [19_clickhouse_source.py](../../../examples/19_clickhouse_source.py)         | [25_clickhouse_sink.py](../../../examples/25_clickhouse_sink.py)        |
| [HTTP](http.md)                    | `connector-http`                    | [20_http_source.py](../../../examples/20_http_source.py)                     | Source-only connector                                                   |
| [WebSocket](websocket.md)          | `connector-websocket`               | [21_websocket_source.py](../../../examples/21_websocket_source.py)           | Source-only connector                                                   |

For finite reads, choose [local files](file.md), [S3 Parquet](s3.md),
[Kafka history](kafka.md#finite-kafka-history), or a database snapshot from
[PostgreSQL](postgresql.md#finite-batch-snapshots),
[MySQL](mysql.md#batch-snapshot), or [ClickHouse](clickhouse.md#finite-batch-collection).
Among the built-in sources, only local files support
[batch Parquet publication](file.md#batch-parquet).

The numbered Python connector examples build an order-total pipeline with Python
expressions, export it to a stream project, and connect native transports to
that graph. All examples filter out nonpositive quantities and project `id`
and `total`.

The source programs read two sample orders, calculate totals,
write Parquet, then read the committed output and check `[20.0, 60.0]` in ID
order. The file example creates its own CSV, JSON Lines, and Parquet inputs;
the other sources use the prepared data on their connector pages. Source
examples read their remote inputs without changing them.

The four `*_sink.py` programs create three local Parquet rows, including a
zero-quantity order, and deliver only `(id, total) = (1, 20.0), (2, 60.0)` to
an empty remote destination. Each checks two delivered rows and its effective
delivery status; its connector page supplies the command to read back the
remote values. File source and sink are both exercised by
`15_file_source.py`. The HTTP and WebSocket transports provide sources.
The [fixed-schema WebSocket and NDJSON pipe example](native-websocket-ndjson.md)
uses an opt-in WebSocket source and a Linux stdout sink.

Start with [example 04](../../../examples/04_continuous_runtime.py) for a
Python-owned source/sink lifecycle, or [example 08](../../../examples/08_streaming_recovery.py)
for recovery. Those examples use application-owned in-memory connectors.
See the [continuous streaming guide](../streaming-guide.md) for lifecycle,
watermarks, and job control.

Shared topics on this page:

- [Connect Python expressions to transports](#connect-python-expressions-to-transports)
- [Prepare the Python environment](#prepare-the-python-environment)
- [Run the Python examples](#run-the-python-examples)
- [Project bindings and secrets](#project-bindings-and-secrets)
- [Delivery boundaries](#delivery-boundaries)
- [Recovery ownership](#recovery-ownership)

## Connect Python expressions to transports

Declare calculations with the root `calc_flow` expression API and exact source
schemas. Bind the native transports by logical program name with
`calc_flow.io.stream_source` and `calc_flow.io.stream_sink`. Use
`Program.stream` for live Arrow results or `Program.start_stream_async` for
external publication with an owned job. See the
[native stream connector API](../../python-api.md#native-stream-connectors).

When editing connector projects directly, use the physical names in the
exported graph and complete the project-v3 connector, state, and delivery
settings before launch.
See [project export](../../projects-guide.md#export-expressions-and-retain-the-right-names).

The numbered Python connector examples share this calculation from
[15_file_source.py](../../../examples/15_file_source.py):

```python
def order_totals(orders: cf.TableExpr) -> cf.TableExpr:
    totals = orders.with_columns(
        total=cf.row.cast(orders["quantity"], "float64") * orders["price"]
    )
    return totals.filter(totals["quantity"] > 0).select("id", "total")
```

The scripts import `calc_flow as cf`, declare `orders` with `cf.table_input`,
and pass `orders.pipe(order_totals)` as a named `cf.Program` output. The
explicit cast matches the `int64` quantity and `float64` price types.
`with_columns`, `filter`, `select`, multiplication, and comparison compose
one native calculation; `pipe` calls this function during declaration.

The source schema must match the transport's Arrow field order, types, and
nullability. File and Kafka examples pass a fixed codec schema. PostgreSQL,
MySQL, and ClickHouse declarations match the prepared non-null database
columns. HTTP and WebSocket infer JSON fields in name order by default, so
their `table_input` schemas use `id`, `price`, `quantity`. WebSocket does not
accept a codec-schema override. HTTP can decode the declared schema when
`fixed_json_schema` is enabled; see
[HTTP Fixed-schema NDJSON](http.md#fixed-schema-ndjson).

Connector configuration and secret references stay data-only. The numbered
examples add transport settings and a checkpoint root in `build_project`
after exporting the graph. You can also pass native `sources`, `sinks`, and
`checkpoint_directory` together to `Program.to_project`. Live static values
and credentials stay outside the document.

## Prepare the Python environment

The default wheel includes the file connector. Run
[example 15](file.md#python-example) after the usual
[installation](../../getting-started.md).

For every service-backed read or write example, build a wheel with its
optional native feature. These are Cargo features, not pip extras; installing
a Python database client does not enable a native connector. From the
repository root, the following builds all listed transports including file.

```bash
uv sync --extra dev --no-install-project --no-install-workspace
uv run --no-sync maturin build --features connector-file,connector-s3,connector-kafka,connector-jetstream,connector-postgresql,connector-mysql,connector-mysql-cdc,connector-clickhouse,connector-http,connector-websocket --out target/connector-wheels
uv pip install --reinstall target/connector-wheels/*.whl
uv run --no-sync python -c 'from calc_flow import Runtime; print([c.name for c in Runtime().capabilities().connectors])'
```

To build just one optional transport alongside the default file connector,
use, for example,
`--features connector-http`. See [source installation](../../getting-started.md#build-and-install-from-source)
for Rust and Python prerequisites. Kafka's vendored native library also
requires a C/C++ compiler, CMake, pkg-config, and curl development headers
(`libcurl4-openssl-dev` on Debian/Ubuntu). Installing the built wheel avoids
leaving a generated native library in `python/calc_flow/`.

Use `--no-sync` for the run commands so uv retains the wheel you selected.
An unavailable connector or missing required environment variable produces
an actionable error. URLs containing credentials are passed through
environment secret references, not embedded in project JSON.

The per-connector service commands use Bash and Docker with loopback-only
published ports. Keep each HTTP/WebSocket server running in a separate terminal; stop
it with Ctrl-C after the consumer completes. Wait for each database or Kafka
service's startup log to report readiness before running its setup command.

## Run the Python examples

Follow each connector page to build its native feature, start its service,
prepare the sample data, and run the linked Python program. All commands run
from the repository root. A missing native feature or required environment
variable is an error; the program points to the example documentation.

The examples construct the complete project in `build_project`, compile it
through `Runtime.compile_stream_project`, and start `StreamingRunner(plan)`.
Finite file/database inputs and the four sink examples await natural completion
with `wait_async()`. Kafka, HTTP, and WebSocket source examples wait for sink
delivery and then drain with `shutdown_async()`. Each example has a 60-second
deadline and awaits `cancel_async()` in its cleanup path.

The scripts remove their local inputs, Parquet results, and checkpoint roots
on exit. Remote tables and Kafka topics retain their data. Run write examples
against the empty, dedicated destinations documented on each page. PostgreSQL
and MySQL append examples fail on duplicate primary keys if rerun without
resetting the demo destination; Kafka and ClickHouse append more data.
Recreating the disposable demo containers gives a fresh environment.

Each invocation creates a new checkpoint lineage. An `exactly_once` status
in the file example or Kafka sink example describes delivery within that job.
These temporary examples do not demonstrate durable recovery across process
restarts.
Use stable checkpoint storage and sink identities for that workflow, following
[recovery ownership](#recovery-ownership).

The runner excludes external services by default:

```bash
uv run --no-sync python scripts/run_examples.py --surface python
```

After all six services, source data, empty sink destinations, and environment
variables are ready, enable the service-backed read/write examples:

```bash
uv run --no-sync python scripts/run_examples.py --surface python --include-services
```

The runner stops on the first failure and preserves its exit code. See the
[example inventory](../../../examples/README.md) for other learning paths.

## Project bindings and secrets

Project v3 selects connectors by the exact data-only identity
`(provider, name, version)`. Built-in transports use provider
`calc-flow-connectors`. MySQL, `mysql-cdc`, S3, JetStream, `websocket-fixed`
and `ndjson-stdout` use version `1.0.0`. File, Kafka, PostgreSQL, ClickHouse,
HTTP and `websocket` use `2.0.0`. A binding contains non-secret options and named
`SecretReference` values. The trusted factory resolves the references when
its owning runtime task opens.

Use `Runtime().capabilities().connectors` to inspect the connectors compiled
into the running Python installation. Check `finite_read` and `finite_write`
for batch support. The [capability record](../../python-api.md#runtime-capabilities)
lists formats and options by lifecycle and direction. The
[project schema](../../../schemas/project-v3.schema.json) is the complete
data-only contract; the per-connector JSON blocks describe fragments of it.
The Python examples build and validate complete documents, including
source/sink bindings, delivery requests, and managed state.

For graph configuration, see [union, windows, and stream joins](../projects.md#union-and-event-time-windows)
and [static input declarations](../../projects-guide.md#static-input-declarations)
in the project guide.

## Delivery boundaries

| Connector and mode         | Replay                     | Sink completion                          | Maximum claim                          |
|----------------------------|----------------------------|------------------------------------------|----------------------------------------|
| File snapshot / Parquet    | Exact file and row cursor  | Atomic epoch directory publication       | Exactly once on supported local FS     |
| S3 Parquet                 | Pinned object version      | Versioned manifest publication           | Exactly once with durable evidence     |
| JetStream                  | Durable consumer sequence  | Source only                              | Durable cursor with broker ACK         |
| MySQL CDC                  | Snapshot and binlog cursor | Source only                              | Requires retained binary logs          |
| Kafka                      | Exact partition offsets    | Transactional target plus compact ledger | Exactly once after ledger preflight    |
| PostgreSQL snapshot        | Unreplayable transaction   | N/A                                      | Best effort source                     |
| PostgreSQL incremental/CDC | Exact composite cursor/LSN | Same-transaction epoch ledger            | Exactly once with transactional sink   |
| MySQL snapshot             | Unreplayable transaction   | N/A                                      | Best effort source                     |
| MySQL incremental          | Exact monotonic cursor     | Same-transaction epoch ledger            | Exactly once under cursor assumptions  |
| ClickHouse polling         | Exact bounded cursor       | Stable insert deduplication token        | At least once; retry deduplicated only |
| HTTP polling               | Unreplayable               | N/A                                      | Best effort                            |
| WebSocket `block`          | Unreplayable               | N/A                                      | Best effort                            |
| WebSocket `drop_oldest`    | Lossy and observable       | N/A                                      | Best effort                            |

HTTP ETag and Last-Modified validators can suppress an unchanged response,
but cannot seek historical endpoint representations. They therefore never
upgrade HTTP to exact replay. ClickHouse deduplication has a server-defined
retention horizon and is not unconditional exactly-once.

Project delivery requests use `"best_effort"`, `"at_least_once"`, or
`"exactly_once"`. An omitted request defaults to at-least-once, but status
reports a best-effort effective guarantee for every route containing a lossy
or unreplayable source. Best-effort requests are never silently upgraded, and
incompatible exactly-once requests fail before connectors open.


## Recovery ownership

Set stream runtime and managed state once at the project root:

```json
{
  "runtime": {
    "mode": "stream",
    "options": {
      "checkpoint_interval_ms": 30000,
      "max_batch_rows": 10000,
      "max_batch_bytes": 67108864
    }
  },
  "state": {"root": ".calc-flow-state/orders", "retention": 3}
}
```

`StreamingRunner` consumes the compiled plan and returns the sole owning job.
A managed v4 runner manifest records source progress, operator segments, and
sink pre-commit evidence. On restart, the runtime selects the latest complete
manifest, restores every participant before opening the data gate, and
finishes any idempotent post-manifest sink commit.

For managed local state, crash-durable checkpoint publication is guaranteed
only on Unix platforms. Windows does not sync parent directory updates; see
the [runtime durability contract](../runtime-envelope.md#manifest-publication-and-recovery).
