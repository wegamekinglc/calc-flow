# ClickHouse connector

[Documentation](../../README.md) / [Connectors](README.md) / ClickHouse

Read bounded snapshots or poll using a frozen Arrow schema and composite
cursor. Sink retries can use stable insert-deduplication tokens.

Identity: `calc-flow-connectors/clickhouse/2.0.0`.

The read example consumes a bounded snapshot; the write example inserts totals.
Use [the source example](#python-source-example) to read into Parquet, or
[the sink example](#python-sink-example) to write from Parquet. Both use
`pipe(order_totals)` with overloaded Python expressions.

## Python source example

Run [19_clickhouse_source.py](../../../examples/19_clickhouse_source.py).
`build_project` freezes the four-column Arrow schema and selects
`(sequence, id)` as the unique cursor. `run` consumes the bounded snapshot,
verifies Parquet totals `[20.0, 60.0]`, and prints at-least-once delivery.

Build a Python wheel with `--features connector-clickhouse`, retaining the
default file connector for local input/output. Follow the
[shared environment preparation](README.md#prepare-the-python-environment)
before the service commands below.

```bash
docker run --rm -d --name calc-flow-example-ch -e CLICKHOUSE_PASSWORD=calcflow-example -p 127.0.0.1:8123:8123 clickhouse/clickhouse-server:24.12
```

Wait for database readiness in `docker logs calc-flow-example-ch`, then
prepare the sample table and run the Python consumer:

```bash
docker exec -i calc-flow-example-ch clickhouse-client --password calcflow-example --multiquery <<'SQL'
CREATE TABLE calc_flow_example_orders (
    sequence Int64,
    id Int64,
    quantity Int64,
    price Float64
) ENGINE=MergeTree ORDER BY (sequence, id);
INSERT INTO calc_flow_example_orders VALUES (1, 1, 2, 10.0), (2, 2, 3, 20.0);
SQL
export CALC_FLOW_CH_URL='http://default:calcflow-example@127.0.0.1:8123'
uv run --no-sync python examples/19_clickhouse_source.py
```

The source freezes its upper cursor at startup and ends when that snapshot
is consumed. Its Arrow schema explicitly matches all four non-null columns.
The prepared rows make `(sequence, id)` unique; MergeTree ordering itself
does not enforce uniqueness. The example requests at-least-once delivery.
See [ClickHouse](#project-configuration) for polling and sink limits.

## Python sink example

Run [25_clickhouse_sink.py](../../../examples/25_clickhouse_sink.py) after
starting the ClickHouse service above. Its finite Parquet input is generated
locally, so it does not depend on the source example or its orders table.
Create an empty destination and verify the inserted values:

```bash
docker exec -i calc-flow-example-ch clickhouse-client --password calcflow-example --multiquery <<'SQL'
CREATE TABLE calc_flow_example_totals (
    id Int64,
    total Float64
) ENGINE=MergeTree ORDER BY id;
SQL
export CALC_FLOW_CH_URL='http://default:calcflow-example@127.0.0.1:8123'
uv run --no-sync python examples/25_clickhouse_sink.py
docker exec calc-flow-example-ch clickhouse-client --password calcflow-example --query 'SELECT id, total FROM calc_flow_example_totals ORDER BY id;'
```

Expect `(1, 20.0)` and `(2, 60.0)`. The Python expression pipeline removes a
zero-quantity third input row; the script checks two delivered rows and
`at_least_once` delivery. This ordinary `MergeTree` example sets
`retry_deduplicated=False`; it does not request insert deduplication or claim
exactly-once delivery.

The script removes its local inputs/checkpoints but retains remote output.
A new invocation has a new checkpoint lineage and appends two more rows to a
populated target. Recreate the disposable service and tables for a fresh demo.
For a persistent application, read the
[recovery rules](README.md#recovery-ownership) and sink limits below.

## Clean up

After the examples complete, stop the disposable demo service:

```bash
docker stop calc-flow-example-ch
```

The `--rm` option removes its container data on stop; the setup above can
recreate it.

## Finite batch collection

Build the Python wheel with `--features connector-clickhouse` to bind a
ClickHouse table to a finite batch project. Use the existing compiled
project API and supply the endpoint through the `url` secret slot.
The binding has a top-level exact Arrow schema and uses the same connector
identity as the streaming source.

```json
{
  "binding": "input",
  "connector": {
    "provider": "calc-flow-connectors",
    "name": "clickhouse",
    "version": "2.0.0"
  },
  "secrets": {
    "url": {"resolver": "environment", "key": "CH_BATCH_URL"}
  },
  "options": {
    "table": "orders",
    "append_only": true,
    "cursor_column": "seq",
    "tie_breaker_column": "id",
    "tie_breaker_unique": true,
    "max_batch_rows": 8192,
    "max_batch_bytes": 67108864
  },
  "schema": [
    {"name": "seq", "data_type": "uint64", "nullable": false},
    {"name": "id", "data_type": "uint64", "nullable": false},
    {"name": "amount", "data_type": "float64", "nullable": true}
  ]
}
```

Use an ordinary `Memory` or `MergeTree` table. The two non-null integer
cursor fields must jointly identify each row. Keep captured rows unchanged
and visible for the entire run, with new rows appending at strictly higher
composite keys. Each run captures the current upper composite key before
scanning. Two scans in the same run share that key. A fresh run captures a
new key. Updates, deletes, table replacement, and inserts below the upper
key fall outside the append-only contract.

The connector checks declared fields against the server catalog, including
nullability. Supported scalar fields are integers, booleans, floats,
`string`, `date32`, `timestamp[ms]`, `timestamp[us]`, and
`timestamp[us, UTC]` with compatible ClickHouse types. The native
JSONEachRow reader sets a page row limit and enforces the byte bound on
the response and decoded batch. The connector forces server overflows to
return errors and disables query caching and implicit limits or offsets.
A scan that ends before the captured key returns an error. A cancelled
collection drops its active HTTP request. The existing project collect row, memory, and timeout
bounds also apply.

```python
import calc_flow as cf

plan = cf.Runtime().compile_batch_project(project_json)
output = plan.collect()["output"]
```

See the [finite ClickHouse benchmark](../../../benchmarks/connectors/batch_clickhouse/README.md).

## Project configuration

These bindings also apply to graphs exported from Python expressions; follow
[expression-to-connector integration](README.md#connect-python-expressions-to-transports)
to supply physical graph bindings and explicit runtime/state settings.

Every source requires a frozen Arrow schema and an explicitly unique composite
cursor. Snapshot mode fixes an upper bound at startup; incremental mode polls
beyond the last accepted `(cursor, tie_breaker)` pair.

```json
{
  "options": {
    "table": "orders",
    "mode": "incremental_query",
    "cursor_column": "event_time",
    "tie_breaker_column": "id",
    "tie_breaker_unique": true,
    "columns": [
      {"name": "event_time", "data_type": "timestamp[us]", "nullable": false},
      {"name": "id", "data_type": "uint64", "nullable": false},
      {"name": "amount", "data_type": "float64", "nullable": false}
    ]
  }
}
```

### ArrowStream snapshot pages

Set `"mode": "snapshot"` and `"read_format": "arrow_stream"` in source
options to receive native Arrow record batches. Omitting `read_format` or
selecting `"json_each_row"` uses JSONEachRow. Cursor catalog queries and the
startup upper bound use JSONEachRow for either page format. The ArrowStream
route requires two non-null integer cursor columns and retains the same
ordered checkpoint position. In Rust, use `ClickHouseSource::from_options`
to select the data-page format. `ClickHouseSource::new(config)` uses JSONEachRow.

The result must match the declared field names, order, types, and
nullability. The ArrowStream profile admits signed and unsigned 8-, 16-,
32-, and 64-bit integers, `bool`, `float32`, `float64`, `string`, `date32`,
`timestamp[ms]`, `timestamp[us]`, and `timestamp[us, UTC]` where the server
emits the corresponding Arrow type. For example, a declared
`timestamp[us, UTC]` field can read a `DateTime64(6, 'UTC')` column. Use the
physical column's nullable flag in each declared field.

Declare an exact fixed-point payload as `decimal128(38, 6)` for a matching
`Nullable(Decimal(38, 6))` column. Precision must be between 1 and 38 and
scale between zero and the precision. ArrowStream checks the physical Arrow
type, precision and scale. JSONEachRow requests quoted decimals and rejects
values with excess precision or scale before Arrow conversion. Nullable
decimal columns preserve nulls. JSONEachRow also requests quoted decimal
cursor values when capturing the snapshot upper bound and reading data pages.
Use integer cursor columns for the ArrowStream profile.

Both the HTTP response and the emitted Arrow batch obey `max_batch_bytes`.
The IPC decoder checks the cumulative record rows against `max_batch_rows`
and requires complete, uncompressed V5 stream framing with at most 1 MiB
of metadata per message. A cancelled read leaves the accepted cursor
unchanged. The source retains the blocking decode until it finishes,
discards its result, and then closes, reopens, or requests the next page.

See the [ClickHouse ArrowStream format](https://clickhouse.com/docs/reference/formats/Arrow/ArrowStream).

### Sink inserts and retries

Source and sink bindings require the `url` secret slot. Each sink specifies
`table`, `pipeline`, and `output`. If you omit `insert_format`, the sink uses
`arrow_stream` for a nonempty schema whose fields all support ArrowStream and
`json_each_row` otherwise. Set `"insert_format": "json_each_row"` to force
JSONEachRow. Explicit `"insert_format": "arrow_stream"` rejects unsupported
schemas. Recovery reuses the prepared block in its recorded format. Older
checkpoints without a format contain JSONEachRow.

Ordinary writes omit the retry token. Set `"retry_deduplicated": true` for a
replicated MergeTree table with `insert_deduplicate=1`. Keep `pipeline` and
`output` stable across restarts. The sink sends `insert_deduplication_token`
as an HTTP query setting for both formats. Retries of an epoch reuse its
token and exact block. Different epochs have different tokens even when
their rows match. The deduplication window is finite, so the project must
still request `"delivery": "at_least_once"`.

Use the final endpoint URL because the sink rejects redirects. It confirms
a write only after reading a complete HTTP 2xx response
with an empty or whitespace-only body of at most 64 KiB. A server exception,
a truncated response, or an oversized body fails the write, including during
recovery.

See the [connector overview](README.md) for shared delivery, secret,
and recovery rules.
