# MySQL connector

[Documentation](../../README.md) / [Connectors](README.md) / MySQL

Read InnoDB consistent snapshots or poll with a monotonic integer cursor.
Sinks support append, upsert, and recoverable epoch transactions.

Identity: `calc-flow-connectors/mysql/1.0.0`.

The read example uses an InnoDB snapshot; the write example appends totals.
Use [the source example](#python-source-example) to read into Parquet, or
[the sink example](#python-sink-example) to write from Parquet. Both use
`pipe(order_totals)` with overloaded Python expressions.

## Python source example

Run [18_mysql_source.py](../../../examples/18_mysql_source.py).
`build_project` selects an InnoDB `snapshot`, resolves `CALC_FLOW_MYSQL_URL`,
and keeps TLS enabled unless the local-demo plaintext opt-in is set. `run`
reads primary-key-ordered pages and verifies Parquet totals `[20.0, 60.0]`
with best-effort delivery.

Build a Python wheel with `--features connector-mysql`, retaining the
default file connector for local input/output. Follow the
[shared environment preparation](README.md#prepare-the-python-environment)
before the service commands below.

```bash
docker run --rm -d --name calc-flow-example-mysql -e MYSQL_ROOT_PASSWORD=calcflow-example -e MYSQL_DATABASE=calcflow -p 127.0.0.1:3306:3306 mysql:8.4
```

Wait for database readiness in `docker logs calc-flow-example-mysql`, then
prepare the sample table and run the Python consumer:

```bash
docker exec -i -e MYSQL_PWD=calcflow-example calc-flow-example-mysql mysql -u root calcflow <<'SQL'
CREATE TABLE calc_flow_example_orders (
    id BIGINT PRIMARY KEY,
    quantity BIGINT NOT NULL,
    price DOUBLE NOT NULL
) ENGINE=InnoDB;
INSERT INTO calc_flow_example_orders VALUES (1, 2, 10.0), (2, 3, 20.0);
SQL
export CALC_FLOW_MYSQL_URL='mysql://root:calcflow-example@127.0.0.1:3306/calcflow'
export CALC_FLOW_MYSQL_PLAINTEXT=1
uv run --no-sync python examples/18_mysql_source.py
```

The source reads a consistent InnoDB snapshot, ordered by primary key, with
best-effort delivery. The plaintext opt-in is for this loopback demo; omit
`CALC_FLOW_MYSQL_PLAINTEXT` for the default verified TLS connection. The
connector identity is `mysql/1.0.0`. Incremental mode requires explicit
monotonic cursor assumptions and does not provide binlog CDC; see
[MySQL](#project-configuration).

## Batch snapshot

Register the `mysql/1.0.0` source in a batch project with one table input and
an explicit Arrow schema. The same `url` secret slot and TLS settings used
for streaming apply. A finite scan opens a read-only InnoDB snapshot at
`REPEATABLE READ`. It acquires the table metadata lock, validates the declared
schema, and anchors the read view before returning the source to the batch
plan. The scan then issues one prepared SELECT for the columns the graph
needs. The collector closes the MySQL session on completion, error, or
cancellation.

The schema's names, signedness, Arrow types, and nullability must match the
requested MySQL columns. Use `max_batch_rows` and `max_batch_bytes` to size
batches. The connector applies the byte budget to the MySQL wire packet,
retained row bytes, and decoded Arrow batches. The minimum byte budget is
1 KiB. The database can return rows in any order from the single SELECT.

Use a wheel built with `--features connector-mysql` for the Python API.
This example reads the orders table from the preceding source setup.

```python
import json

import calc_flow as cf

project = {
    "format_version": 3,
    "id": "batch-orders",
    "name": "batch-orders",
    "runtime": {"mode": "batch", "options": {"max_rows": 10000}},
    "graph": {
        "name": "batch-orders",
        "nodes": [
            {
                "id": "orders",
                "operator": {"kind": "expression", "select": ["id", "price"]},
            }
        ],
    },
    "sources": [
        {
            "binding": "input",
            "connector": {
                "provider": "calc-flow-connectors",
                "name": "mysql",
                "version": "1.0.0",
            },
            "options": {"table": "calc_flow_example_orders", "tls": False},
            "secrets": {
                "url": {"resolver": "environment", "key": "CALC_FLOW_MYSQL_URL"}
            },
            "schema": [
                {"name": "id", "data_type": "int64", "nullable": False},
                {"name": "price", "data_type": "float64", "nullable": False},
            ],
        }
    ],
}
plan = cf.Runtime().compile_batch_connector_project(json.dumps(project))
orders = plan.collect()["output"]
```

The example uses plaintext for the loopback service. Release deployments
use verified TLS by default. Use `await plan.collect_async()` in an async
application.

## Managed binlog CDC

The optional `mysql-cdc` source captures a consistent InnoDB snapshot and
continues from its exact MySQL binlog position. Enable the Rust `mysql-cdc`
feature and call `register_mysql_cdc_connector`, or build the Python wheel
with `--features connector-mysql-cdc`. Python uses the existing Project and
StreamingRunner APIs.

```json
{
  "binding": "input",
  "connector": {
    "provider": "calc-flow-connectors",
    "name": "mysql-cdc",
    "version": "1.0.0"
  },
  "watermark": { "policy": "disabled" },
  "schema": [
    { "name": "op", "data_type": "string", "nullable": false },
    { "name": "before_id", "data_type": "uint64", "nullable": true },
    { "name": "before_value", "data_type": "string", "nullable": true },
    { "name": "after_id", "data_type": "uint64", "nullable": true },
    { "name": "after_value", "data_type": "string", "nullable": true }
  ],
  "options": {
    "table": "orders",
    "primary_key": "id",
    "value_column": "body",
    "replication_server_id": 34001,
    "max_batch_rows": 4096,
    "max_batch_bytes": 4194304,
    "timeout_seconds": 15
  },
  "secrets": {
    "url": { "resolver": "environment", "key": "CALC_FLOW_MYSQL_CDC_URL" },
    "tls_ca": { "resolver": "environment", "key": "CALC_FLOW_MYSQL_CDC_CA" }
  }
}
```

Use MySQL 8.4 and an InnoDB table with exactly two visible columns in physical
order. The first is a `BIGINT UNSIGNED` primary key. The second is
`TEXT NOT NULL` with collation `utf8mb4_0900_ai_ci`. The key may use
`AUTO_INCREMENT`. No other column extras are supported. Use a nonempty
password and `caching_sha2_password`. Select the database in
the URL and supply the public CA bundle as PEM text. Use a replication
server ID unique among active readers. The reader needs `SELECT` on the
table and server permissions for the global read lock and replication.

The admitted binlog profile is ROW with CRC32, FULL row images, FULL column
metadata, and Zstandard transaction compression. Use a dedicated source
binary log for the supported single-table workload. An incompatible event,
DDL, another table map, or an unavailable file stops the read.
Transactions are capped at 64 emitted row changes, 256 inner events, and
64 KiB expanded data. Each initial or live image value is capped at
256 UTF-8 bytes. The row, byte, and deadline options also bound the whole
initial snapshot before it emits any rows. During replication,
`timeout_seconds` bounds the wait for each complete packet, including
heartbeats on an idle connection. Reopen a timed-out source from its last
durable checkpoint. Recovery checks the server UUID, binary log and
schema using one session without acquiring another global read lock.
The initial snapshot still requires that lock.

### Following binlog rotation

By default the reader stops when the binlog rotates. For a new project,
set `"follow_rotation": true` in the source `options` to continue between
complete transactions. The reader accepts only a physical rotation to
byte 4 of the next file with the same basename and a consecutive six-digit
suffix. It opens a fresh TLS dump and verifies the original server UUID,
requested file and offset, and binlog v4 format with CRC32. A gap, a
rotation inside a transaction, a changed identity, or a failed verification
stops the source. It never seeks to the latest file.

Rotation and heartbeats leave the checkpoint cursor unchanged. Keep the
previous file and every intervening file until the first transaction in
a later file has a durable checkpoint. A restart before that checkpoint
reads the same rotations again. The version 1 cursor advances its sequence
once per committed transaction, even across multiple rotations.

Existing projects can keep their checkpoints by leaving the option omitted.
Adding or changing the option changes the project fingerprint. Use a new
checkpoint lineage for that change and plan for a fresh initial snapshot.

### Change records

| Field          | Arrow type | Nullable |
|----------------|------------|----------|
| `op`           | `string`   | false    |
| `before_id`    | `uint64`   | true     |
| `before_value` | `string`   | true     |
| `after_id`     | `uint64`   | true     |
| `after_value`  | `string`   | true     |

`snapshot` and `insert` populate the after image, `delete` populates the
before image, and `update` has both. Initial rows follow primary-key order.
Live rows follow transaction order. The initial image, including an empty
image, has one cursor. Live changes and their cursor become eligible together
after a complete transaction ends in XID. Recovery verifies the server and
table and resumes the persisted file offset. Use managed checkpoint storage
and a compatible sink when restart consistency is required. Keep binlog
filenames unique and append-only across the checkpoint lineage. Start a
new lineage after a binary log reset or restoration of an earlier MySQL
backup.

For the local combined Rust coverage command, enable the real CDC fixture
with `CALC_FLOW_MYSQL_CDC_TEST_URL`, `CALC_FLOW_MYSQL_CDC_WRITER_URL`, and
`CALC_FLOW_MYSQL_CDC_TEST_CA_PEM`. CI provisions an isolated TLS fixture.

The twice-daily native benchmark verifies the snapshot, recovered commit and
both physical cuts independently. [Benchmark and evidence](../../../benchmarks/connectors/mysql_managed_cdc/README.md)

## Native initial snapshot cut proof

Trusted Rust callers can use
`calc_flow_connectors::mysql::snapshot_cut::MySqlSnapshotCut` with the same
finite binding schema, row and byte limits, and verified TLS default. Two
connections reach the same MySQL 8.4 server. One holds a global read lock
while it reads the server UUID and unfiltered ROW binary log file and next
position. The second starts an InnoDB read-only `REPEATABLE READ` snapshot
and acquires a table metadata lock. The table must have a primary key and
match the exact Arrow projection. The metadata lock keeps that table's
schema and primary key stable through the scan. The first connection
releases the global lock before the caller receives the cut. New writes
can commit while the snapshot maintains its original view.

Use an account with table SELECT and server FLUSH_TABLES or RELOAD and
REPLICATION CLIENT privileges. The freeze phase uses the shorter of
`timeout_seconds` and five seconds. Keep the server's binary log available
and use logged transactions on the target. Consuming the cut yields one
bounded, primary-key-ordered scan. Exhausting or dropping it releases the
snapshot, and an unused cut can be closed explicitly. The coordinate is
evidence for this live view. An interrupted snapshot requires a new cut.
Project and Python registrations continue to expose finite snapshots and
monotonic polling. Binlog decoding, offset recovery, and CDC delivery
are separate work.

[Initial snapshot cut benchmark](../../../benchmarks/connectors/mysql_snapshot_cut/README.md) ·
[MySQL global read locks](https://dev.mysql.com/doc/refman/8.4/en/flush.html) ·
[MySQL consistent snapshot](https://dev.mysql.com/doc/refman/8.4/en/commit.html) ·
[MySQL binary log status](https://dev.mysql.com/doc/refman/8.4/en/show-binary-log-status.html)

## Python sink example

Run [24_mysql_sink.py](../../../examples/24_mysql_sink.py) after starting
the MySQL service above. It generates its own finite Parquet input; the
source example and its orders table are not prerequisites. Prepare an empty
InnoDB destination, run the writer, then query it:

```bash
docker exec -i -e MYSQL_PWD=calcflow-example calc-flow-example-mysql mysql -u root calcflow <<'SQL'
CREATE TABLE calc_flow_example_totals (
    id BIGINT PRIMARY KEY,
    total DOUBLE NOT NULL
) ENGINE=InnoDB;
SQL
export CALC_FLOW_MYSQL_URL='mysql://root:calcflow-example@127.0.0.1:3306/calcflow'
export CALC_FLOW_MYSQL_PLAINTEXT=1
uv run --no-sync python examples/24_mysql_sink.py
docker exec -e MYSQL_PWD=calcflow-example calc-flow-example-mysql mysql -u root calcflow -e 'SELECT id, total FROM calc_flow_example_totals ORDER BY id;'
```

The two output rows are `(1, 20.0)` and `(2, 60.0)`. A reusable Python
expression function calculates totals and removes the zero-quantity third
order. The sink uses `append` and checks two delivered rows with
`at_least_once` status. Plaintext is enabled only for this loopback demo;
otherwise leave `CALC_FLOW_MYSQL_PLAINTEXT` unset for verified TLS.

The script removes local inputs/checkpoints, retains remote rows, and starts
a new lineage each time. Rerunning against the populated target fails on
duplicate primary keys. Recreate the disposable service and tables for a
fresh run; use stable state and sink identities for
[durable recovery](README.md#recovery-ownership).

## Clean up

After the examples complete, stop the disposable demo service:

```bash
docker stop calc-flow-example-mysql
```

The `--rm` option removes its container data on stop; the setup above can
recreate it.

## Project configuration

These bindings also apply to graphs exported from Python expressions; follow
[expression-to-connector integration](README.md#connect-python-expressions-to-transports)
to supply physical graph bindings and explicit runtime/state settings.

Enable the Rust connector crate's `mysql` feature, or build the Python binding
with `--features connector-mysql`. Register Rust factories with
`register_mysql_connectors`; the Python binding registers them automatically
and exposes them through `Runtime().capabilities().connectors`. The default
wheel still includes only `file`.

```json
{
  "sources": [{
    "binding": "input",
    "connector": {
      "provider": "calc-flow-connectors",
      "name": "mysql",
      "version": "1.0.0"
    },
    "secrets": {"url": {"resolver": "environment", "key": "CALC_FLOW_MYSQL_URL"}},
    "options": {
      "table": "orders",
      "mode": "incremental_query",
      "cursor_columns": ["id"],
      "assume_monotonic_cursor": true,
      "max_batch_rows": 8192,
      "max_batch_bytes": 8388608,
      "poll_interval_ms": 1000
    },
    "watermark": {"policy": "disabled"}
  }],
  "sinks": [{
    "binding": "output",
    "connector": {
      "provider": "calc-flow-connectors",
      "name": "mysql",
      "version": "1.0.0"
    },
    "secrets": {"url": {"resolver": "environment", "key": "CALC_FLOW_MYSQL_URL"}},
    "options": {
      "table": "orders_out",
      "mode": "transactional",
      "pipeline": "orders-copy",
      "output": "orders",
      "max_epoch_rows": 100000,
      "max_epoch_bytes": 67108864
    },
    "delivery": "exactly_once"
  }]
}
```

The `url` secret contains `mysql://user:password@host:3306/database`; options
reject inline credentials and unknown keys. Identifiers are ASCII names of
1 to 64 bytes, quoted with backticks; select the database in the URL rather
than qualifying `table`. TLS verifies the server certificate and hostname by
default. `tls: false` explicitly enables plaintext for a trusted local test
service. `timeout_seconds` defaults to 30 and bounds database operations.
Connections use UTC and strict SQL conversion; errors expose server codes and
SQLSTATE without SQL values, passwords, or connection URLs.

Both source modes require an existing InnoDB table. `snapshot` is the default
and reads a single repeatable-read consistent transaction in bounded pages,
ordered by the table's required primary key. Pages use a primary-key keyset
condition when every key column is present in the projection; projections that
omit a key column retain OFFSET pagination. A snapshot cannot resume its
original transaction after restart; use a best-effort delivery request.
The optional `columns` list contains exact `ArrowFieldSpec` projections,
including nullability. Unsupported types, schema drift, and oversized batches
fail before advancing the returned cursor.

`incremental_query` requires non-null integer cursor columns containing a
complete unique index. Composite cursors use lexicographic ordering and bound
parameters. Set `assume_monotonic_cursor: true` only when rows are immutable,
retained for replay, and become visible in strictly increasing cursor order.
`AUTO_INCREMENT` alone does not establish commit ordering across concurrent
transactions. Updates, deletes, late commits below the cursor, and binlog CDC
are outside this mode's contract. The connector validates the index and types;
the application owns the immutability, retention, and commit-order assumptions.
This mode advertises exact positioning only under those assumptions.

Every page read in both modes re-queries `information_schema.COLUMNS` for
fail-closed schema drift detection before fetching rows, adding one metadata
round trip per page alongside the data query. With small pages or a low
`poll_interval_ms` (down to 1 ms), this check roughly doubles statement
traffic against the server. Prefer larger `max_batch_rows` pages and a higher
`poll_interval_ms` when the schema is stable. The per-page check cannot be
disabled: undetected drift would silently misalign decoded columns.

| MySQL type                 | Arrow representation                         |
|----------------------------|----------------------------------------------|
| Signed/unsigned integers   | Corresponding signed/unsigned integer width  |
| `MEDIUMINT`                | `int32` / `uint32`                           |
| `YEAR`                     | `uint16`                                     |
| `FLOAT`, `DOUBLE`          | `float32`, `float64`                         |
| Text, enum, set, JSON      | UTF-8 string                                 |
| `DECIMAL`                  | Exact decimal string                         |
| Binary, blob, bit          | Binary bytes                                 |
| `DATE`                     | `date32`                                     |
| `DATETIME`, `TIMESTAMP`    | `timestamp[us]`, UTC session                 |
| `TIME`                     | Signed `HH:MM:SS.ffffff` string              |

`TINYINT(1)` remains an integer on reads. Sinks additionally accept Arrow
booleans and `decimal128`, using bound parameters without float conversion.
Invalid/zero dates and non-finite sink floats fail closed. Unsigned 64-bit
integers retain their full range in Arrow and checkpoint cursor payloads.

## Sink validation and recovery

Sink modes are `append` (default), `upsert`, and `transactional`. Append and
upsert commit each batch atomically, using multi-row statements capped at
1000 rows and bounded by MySQL parameter limits and the configured byte budget.
All statement chunks share the batch transaction. Upsert uses MySQL's unique/primary key
conflict semantics and updates all supplied columns; it does not accept a
PostgreSQL-style conflict target.

Every sink batch passes the connector's Arrow type and value conversion checks
before staging changes the epoch's records, row/byte totals, or encoded data.
These checks reject `NaN`, positive and negative infinity, and Arrow dates or
microsecond timestamps outside the connector's conversion range. A rejected
batch leaves the staged epoch unchanged. These are connector conversion checks;
target-table constraints and database or network failures can still fail the
database write.

Transactional mode stages bounded immutable Arrow segments with incremental
IPC encoding. Value rejection happens during `write`, before `pre_commit` and
durable manifest publication, so an epoch containing these invalid values
cannot publish a new recovery checkpoint. Once the manifest is durable, the
sink inserts data and the epoch ledger in one InnoDB transaction.

Recovery validates the sink identity, epoch, schema, rows, and segment checksum,
then applies the same conversion checks to every prepared value before writing. A
repeated epoch with different content fails even when its row count matches.
Retain the reserved `calc_flow_mysql_epoch_ledger` table for the entire
checkpoint lineage. Use stable, distinct `pipeline`/`output` identities for
independent sink lineages.
Target tables must exist; the connector creates only its validated ledger.
Exactly-once assumes transactional target-side effects, so triggers must not
write to nontransactional tables or perform external effects.

After a conversion error stops a transactional job, the previous valid
checkpoint remains available. Correct the rejected input in a source that can
replay from the saved cursor, then restart the compatible job with the same
managed state, sink identities, and ledger. Recovery resumes from that cursor
and the ledger prevents duplicate writes for an already committed epoch.
Invalid input is not skipped automatically. If a published manifest already
references invalid prepared values, recovery rejects them; it does not repair
the manifest or automatically fall back to an older checkpoint.

The MySQL 8.4 service tests require `CALC_FLOW_CONNECTOR_CONTAINERS=1` and
`CALC_FLOW_MYSQL_TEST_URL`. Run them with
`cargo test -p calc-flow-connectors --features mysql --test mysql_connector -- --ignored --test-threads=1`.
The combined Rust coverage runner requires this service alongside Kafka,
PostgreSQL CDC, and ClickHouse.

See the [connector overview](README.md) for shared delivery, secret,
and recovery rules.
