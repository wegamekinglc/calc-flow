# PostgreSQL connector

[Documentation](../../README.md) / [Connectors](README.md) / PostgreSQL

Read repeatable-read snapshots, poll with composite cursors, or consume
logical CDC. Sinks support append, upsert, and transactional epoch writes.

Identity: `calc-flow-connectors/postgresql/2.0.0`.

The read example uses a snapshot; the write example appends calculated totals.
Use [the source example](#python-source-example) to read into Parquet, or
[the sink example](#python-sink-example) to write from Parquet. Both use
`pipe(order_totals)` with overloaded Python expressions.

## Finite batch snapshots

Use the `postgresql` connector in a batch project's `sources` with an exact
Arrow `schema`, a lowercase `table` name and the `url` secret reference.
Omit `format` and use `mode: "snapshot"` or omit `mode`. The finite plan owns
one read-only, repeatable-read transaction and fetches projected columns
through a server cursor. Concurrent row commits after the snapshot begins
are outside the result. The reader preserves the order emitted by PostgreSQL,
which may vary between snapshots. The table remains protected against schema-rewriting
operations for the lifetime of the transaction.

Use `collect` or `collect_async` on the compiled finite connector plan. Each run
opens a fresh snapshot without a durable replay identity. The local atomic
Parquet publisher requires a local file snapshot identity. Use the streaming
PostgreSQL connector for incremental polling and logical change capture.

`max_batch_rows` defaults to 8,192 and accepts 1 through 65,536. The source
checks both retained PostgreSQL row data and decoded Arrow output against
`max_batch_bytes`, which defaults to 8 MiB and accepts up to 256 MiB.
An individual wire message can arrive before its size can be checked.
The plan's separate row and memory budgets bound collection.

## Python source example

Run [17_postgresql_source.py](../../../examples/17_postgresql_source.py).
`build_project` selects `snapshot` on `calc_flow_example_orders` and resolves
its URL through `CALC_FLOW_PG_URL`. `run` reads one-row pages until the source
ends, verifies Parquet totals `[20.0, 60.0]`, and prints best-effort delivery.

Build a Python wheel with `--features connector-postgresql`, retaining the
default file connector for local input/output. Follow the
[shared environment preparation](README.md#prepare-the-python-environment)
before the service commands below.

```bash
docker run --rm -d --name calc-flow-example-pg -e POSTGRES_PASSWORD=calcflow-example -p 127.0.0.1:5432:5432 postgres:16
```

Wait for database readiness in `docker logs calc-flow-example-pg`, then
prepare the sample table and run the Python consumer:

```bash
docker exec -i calc-flow-example-pg psql -U postgres -v ON_ERROR_STOP=1 <<'SQL'
CREATE TABLE calc_flow_example_orders (
    id BIGINT PRIMARY KEY,
    quantity BIGINT NOT NULL,
    price DOUBLE PRECISION NOT NULL
);
INSERT INTO calc_flow_example_orders VALUES (1, 2, 10.0), (2, 3, 20.0);
SQL
export CALC_FLOW_PG_URL='postgresql://postgres:calcflow-example@127.0.0.1:5432/postgres?sslmode=disable'
uv run --no-sync python examples/17_postgresql_source.py
```

The source reads one repeatable-read transaction and ends naturally. It uses
best-effort delivery because a restarted process cannot recreate that
transaction. `sslmode=disable` here is specific to the local demo service.
For incremental polling and logical CDC configuration, including publication
and slot ownership, see [PostgreSQL](#project-configuration).

## Python sink example

Run [23_postgresql_sink.py](../../../examples/23_postgresql_sink.py) after
starting the PostgreSQL service above. It creates its own finite Parquet
input, so it does not depend on the source example or its orders table.
Prepare an empty, dedicated output table, run the script, then read it back:

```bash
docker exec -i calc-flow-example-pg psql -U postgres -v ON_ERROR_STOP=1 <<'SQL'
CREATE TABLE calc_flow_example_totals (
    id BIGINT PRIMARY KEY,
    total DOUBLE PRECISION NOT NULL
);
SQL
export CALC_FLOW_PG_URL='postgresql://postgres:calcflow-example@127.0.0.1:5432/postgres?sslmode=disable'
uv run --no-sync python examples/23_postgresql_sink.py
docker exec calc-flow-example-pg psql -U postgres -c 'SELECT id, total FROM calc_flow_example_totals ORDER BY id;'
```

The result has exactly two rows: `(1, 20.0)` and `(2, 60.0)`. The script
casts quantity to `float64`, multiplies by price, filters the third order's
zero quantity, and selects `id` and `total`. Its `append` sink reports
`at_least_once`; the script checks delivered row count and effective delivery.
It removes only local inputs/checkpoints and leaves remote rows intact.
Rerunning with the same populated target fails on duplicate primary keys.
Recreate the disposable service and tables to repeat from an empty destination.
Each invocation has a new temporary checkpoint lineage; use the durable
[recovery workflow](README.md#recovery-ownership) for restarts.

## Clean up

After the examples complete, stop the disposable demo service:

```bash
docker stop calc-flow-example-pg
```

The `--rm` option removes its container data on stop; the setup above can
recreate it.

## Project configuration

These bindings also apply to graphs exported from Python expressions; follow
[expression-to-connector integration](README.md#connect-python-expressions-to-transports)
to supply physical graph bindings and explicit runtime/state settings.

All PostgreSQL bindings require the secret slot `url`, for example:

```json
{
  "secrets": {
    "url": {"resolver": "environment", "key": "CALC_FLOW_PG_URL"}
  }
}
```

A repeatable-read snapshot uses `"mode": "snapshot"` and reads bounded pages
from a server-side cursor inside that transaction. It is intentionally
unreplayable because a restarted process cannot recreate the same database
transaction. Exact incremental polling uses a unique ordered composite cursor:

```json
{
  "options": {
    "table": "orders",
    "mode": "incremental_query",
    "cursor_columns": ["updated_at", "id"],
    "poll_interval_ms": 500,
    "max_batch_rows": 8192,
    "max_batch_bytes": 67108864
  }
}
```

Incremental polling requires every cursor column to be `NOT NULL` and the
cursor to cover every key of a complete, valid, non-partial, non-expression
unique index. A nullable cursor column or a partial/expression unique index is
rejected when the source opens. A column named `sequence` is supported, even
in a composite cursor. The connector stores its value separately from the
batch counter. Older cursors for other column names remain readable. An older
cursor that used `sequence` lost that column's value and cannot be restored.
Reconcile the last delivered row with the source before restarting the job.

Logical CDC requires a frozen Arrow schema, an existing publication, and an
explicit durable slot policy:

```json
{
  "options": {
    "table": "orders",
    "mode": "logical_cdc",
    "slot": "calc_flow_orders",
    "publication": "calc_flow_publication",
    "slot_policy": "create_with_snapshot",
    "binary_protocol": true,
    "require_before": true,
    "columns": [
      {"name": "id", "data_type": "int64", "nullable": false},
      {"name": "event_time", "data_type": "timestamp[us]", "nullable": false},
      {"name": "amount", "data_type": "float64", "nullable": false}
    ],
    "max_transaction_rows": 1000000,
    "max_transaction_bytes": 268435456
  }
}
```

For logical CDC, `binary_protocol` defaults to binary `pgoutput` on PostgreSQL
14 and later. Set it to `false` to request text. Older servers always use
text, even when the option is `true`. Both formats reject infinite dates and
timestamps during decoding.

The connection URL must select `sslmode` explicitly. `sslmode=require` and
`sslmode=verify-full` both require certificate-chain and hostname verification,
`sslmode=verify-ca` verifies the chain without the hostname, `sslmode=disable`
is the explicit local/demo exception, and omitting `sslmode` or using
`sslmode=prefer` is rejected for logical CDC because it can downgrade to
plaintext. Verification uses the built-in Mozilla roots; custom CA files are
not accepted by this connector yet.

The exported snapshot and `pgoutput` start LSN form one gap-free boundary.
Large transactions may produce several bounded batches, but checkpoint
admission remains closed until the transaction's final batch is accepted. A
project binding also forwards the source's checkpoint gate and sends
replication feedback only after durable publication. An empty initial snapshot
delivers a typed zero-row batch to persist its LSN. If the replication task
has stopped before terminal publication, the checkpoint retains the LSN
even though the slot's `confirmed_flush_lsn` can lag. Check retained WAL
before retiring the slot. A shutdown that
interrupts a multi-batch cut cannot publish that partial cursor. Resume
from the last complete checkpoint. Older checkpoints do not identify
partial cuts, so reconcile historical jobs that stopped in the middle of
a snapshot or transaction with the source before resuming. A
transactional sink uses `"mode": "transactional"` plus stable `pipeline` and
`output` options; it writes the epoch ledger and target rows in the same
database transaction. `append` and `upsert` remain at-least-once modes.

The sink adds target, schema, and payload hashes to an existing ledger table
when it opens. Older ledger rows have no such hashes. Recovery of an epoch
recorded by an older version fails closed because its payload cannot be
authenticated. Reconcile that epoch against the target table and durable
checkpoint before resuming; do not remove the ledger row to force a replay.

### Ordinary append statement size

Ordinary append defaults to one parameterized INSERT per row. To group
nearby rows into one prepared INSERT, set an explicit statement size:

```json
{
  "options": {
    "table": "orders_out",
    "mode": "append",
    "pipeline": "orders",
    "output": "warehouse",
    "append_statement_rows": 256
  }
}
```

`append_statement_rows` accepts integers from 1 through 1,024. The sink
also caps each statement at 65,535 parameters and uses an 8 MiB budget
for the estimated buffer of converted values. A row that exceeds the budget
uses a single-row statement. All statements for one `write(Batch)` share
one transaction, so failure in a later statement rolls back the entire
batch and preserves prior successful writes.

Use grouping only if the destination accepts one statement for multiple
rows. Statement-level triggers, transition tables, defaults based on
`statement_timestamp()`, and other statement-scoped behavior observe
different boundaries. Grouping is available in append mode.

See the [benchmark report](../../../benchmarks/connectors/postgres_append/README.md)
for the paired native connector comparison.

See the [connector overview](README.md) for shared delivery, secret,
and recovery rules.
