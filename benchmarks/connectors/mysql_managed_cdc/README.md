# Managed MySQL CDC benchmark

The [benchmark suite](../../../.github/workflows/benchmark-suite.yml) runs
this profile at 06:00 and 18:00 Asia/Shanghai. The measurement follows
the independent verification and raw evidence pattern of
[PR #837](https://github.com/wegamekinglc/calc-flow/pull/837).

## Measurement plan

One native compiled streaming project snapshots 512 ordered InnoDB rows
over verified TLS in one batch at its 512-row admission limit. After the
Rust worker verifies the first durable checkpoint and cancels the job, a
separate native MySQL
client commits two inserts, an update and a delete in one Zstandard-compressed
transaction. A fresh managed runner restores from the saved checkpoint,
emits the four typed changes in transaction order, and checkpoints again.
The fixture includes UTF-8 values and the largest unsigned 64-bit key.

The observer checks both durable cursor positions against the server UUID
and physical binlog offsets obtained independently through the native
client. `SHOW BINLOG EVENTS` identifies the compressed payload, its table
maps, ordered row events and terminal XID. PyArrow reads both IPC results
and checks exact schemas and ordered values. Separate SQL reads verify the
initial state and the committed final state. A bounded best-effort Arrow
observer serves as the measurement sink for this absolute source recovery
profile.

One warmup precedes ten fresh measured worker processes. Each process
reports first visible output, Arrow drain and checkpoint completion for
both phases. The external observer records the verified duration, GNU
time CPU usage and peak RSS. The fixed 600-second budget includes SQL
fixture preparation, warmup, process startup, verification and cleanup.
The optimized build runs separately.

## Reproduce on Linux

Provision a disposable MySQL 8.4 server with unfiltered ROW binary logging,
FULL row images and metadata, transaction compression, and a server
certificate matching the URL host. Set `CALC_FLOW_MYSQL_CDC_BENCH_TLS_CA`
to the public CA PEM filename.

- `CALC_FLOW_MYSQL_CDC_BENCH_URL` uses the connector account with table
  SELECT, FLUSH_TABLES, REPLICATION CLIENT and REPLICATION SLAVE.
- `CALC_FLOW_MYSQL_CDC_BENCH_SQL_URL` uses a separate fixture account with
  schema SELECT, CREATE, DROP, INSERT, UPDATE, DELETE, REPLICATION CLIENT
  and REPLICATION SLAVE.
- `CALC_FLOW_MYSQL_CDC_BENCH_CLI` optionally selects the native MySQL
  executable. The observer also requires PyArrow, GNU time and taskset.

Choose distinct allowed CPUs for the Rust worker and the observer. For
local measurements, pin the disposable server to other CPU IDs where
available.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --no-default-features \
  --features mysql-cdc --example mysql_managed_cdc_benchmark
python -m benchmarks.connectors.mysql_managed_cdc.run \
  --binary target/release/examples/mysql_managed_cdc_benchmark \
  --output target/mysql-managed-cdc-benchmark/profile --cpu 24 --observer-cpu 25
```

The output includes all observations, source and binary hashes, fixture SQL,
per-sample CPU and RSS, worker receipts, durable manifests, ordered SQL and
binlog traces, and independent Arrow IPC files.

## Reviewed local optimized result

The final connector enforces the exact declared five-field Arrow schema
during project compilation and caps the TLS CA bundle at 64 KiB. The
reviewed binary ran one warmup and ten samples with the same workload and
CPU allocation after an 11.90-second incremental release build. The full profile took
3.04 seconds and again verified 5,120 snapshot rows and 40 CDC rows.
Every Arrow result matched the initial profile's digest.

| Median                      | Snapshot | Restore and CDC |
|-----------------------------|----------|-----------------|
| First output                | 55.18 ms | 34.44 ms        |
| Drain to Arrow IPC          | 55.25 ms | 34.51 ms        |
| Checkpoint and cancellation | 66.20 ms | 45.21 ms        |

The complete externally verified scenario took
201.68 ms at the median. The worker median used
51.06 MiB peak RSS and 10 ms CPU at GNU time's 10 ms resolution.

[Reviewed samples and source hashes](evidence/reviewed/native-release.json) ·
[Build and pinning](evidence/reviewed/build.json) ·
[Per-worker CPU and RSS](evidence/reviewed/worker-usage.csv) ·
[First reviewed binlog trace](evidence/reviewed/binlog-run-0.tsv) ·
[Snapshot manifest](evidence/reviewed/checkpoint-snapshot-run-0.json) ·
[Restored commit manifest](evidence/reviewed/checkpoint-changes-run-0.json)

## Initial local optimized result

Ten measured runs verified 5,120 snapshot rows and 40 ordered change
images on MySQL 8.4.13 with Rust 1.95.0, CPython 3.14.4 and PyArrow 24.0.0
on Linux x86-64. CPU 24 ran the Rust worker, CPU 25 ran the observer,
and CPUs 26–27 ran MySQL. All ten runs produced the same pair of Arrow
IPC digests. The complete profile took 3.19 seconds. The final incremental
release build took 6.41 seconds after the 185.11-second initial build
with cached dependencies.

| Median                      | Snapshot | Restore and CDC |
|-----------------------------|----------|-----------------|
| First output                | 60.63 ms | 37.72 ms        |
| Drain to Arrow IPC          | 60.71 ms | 37.79 ms        |
| Checkpoint and cancellation | 72.19 ms | 50.84 ms        |

The full externally verified scenario took 209.94 ms at the median.
The worker median used 51.11 MiB peak RSS and 10 ms CPU at GNU time's
10 ms resolution.

[Raw samples and exact source hashes](evidence/native-release.json) ·
[Build and CPU affinity](evidence/build.json) ·
[Host CPU topology](evidence/host-cpu.json) ·
[Fixture SQL](evidence/workload.mysql.txt) ·
[Per-worker CPU and RSS](evidence/worker-usage.csv)

[SQL before the cut](evidence/oracle-before.tsv) ·
[SQL after commit](evidence/oracle-after.tsv) ·
[Compressed transaction and XID](evidence/binlog-run-0.tsv) ·
[Snapshot IPC](evidence/snapshot-run-0.arrow) ·
[Change IPC](evidence/changes-run-0.arrow) ·
[Snapshot manifest](evidence/checkpoint-snapshot-run-0.json) ·
[Restored commit manifest](evidence/checkpoint-changes-run-0.json)
