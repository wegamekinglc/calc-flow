# MySQL initial snapshot cut benchmark

The [benchmark suite](../../../.github/workflows/benchmark-suite.yml) schedules
this profile at 06:00 and 18:00 Asia/Shanghai. It uses one isolated MySQL 8.4
primary and stores the worker identity, commit event trace, independent SQL
rows, Arrow IPC and per-worker resource usage.

## Measurement plan

One fixed 4,096-row InnoDB table exercises the standalone native initial
snapshot cut. A fresh native worker captures the UUID and next binary log
position and holds a read-only view. An independent MySQL client first
checks the recorded identity and exact file position. It then updates, deletes
and inserts one row in a single committed transaction before allowing the
worker to scan its view. The observer checks that all three row-change events
begin at the cut, end at the externally observed commit, and refer to the
fixture table. After the scan, a fresh SQL read must contain all three changes.
Independent PyArrow IPC readback compares the exact projected schema, row
order and values with the pre-cut SQL rows and fixture formula. Each worker
returns Arrow batches of at most 128 rows.

The workload has one warmup and ten fresh measured processes. This is an
absolute measurement of new behavior. It records native cut and scan times,
verified drain from worker launch through SQL, event and Arrow checks,
process CPU time and peak RSS. The 600-second budget includes setup, warmup,
worker startup, verification and fixture cleanup. The release build runs
separately. The evidence follows the external verification pattern used in
[PR #837](https://github.com/wegamekinglc/calc-flow/pull/837).

## Reproduce on Linux

Set `CALC_FLOW_MYSQL_SNAPSHOT_URL` for the native snapshot account. That
account needs table SELECT, FLUSH_TABLES or RELOAD, and REPLICATION CLIENT.
Set `CALC_FLOW_MYSQL_BENCH_URL` for the independent client that owns the
disposable fixture table. It requires REPLICATION CLIENT and REPLICATION
SLAVE to inspect the binary log independently in this benchmark. Use an
isolated, local MySQL 8.4 service with unfiltered ROW binary logging. The
worker explicitly disables TLS for that local fixture. Choose separate allowed
CPU IDs for the Rust worker and SQL/PyArrow observer.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --no-default-features \
  --features mysql --example mysql_snapshot_cut_benchmark
taskset -c 12 python -m benchmarks.connectors.mysql_snapshot_cut.run \
  --binary target/release/examples/mysql_snapshot_cut_benchmark \
  --output target/mysql-snapshot-cut --cpu 10
```


## Local optimized result

The profile ran against MySQL 8.4.13 with Rust 1.95, CPython 3.13.18 and
PyArrow 24 on Linux x86-64. CPU 10 ran the worker, CPU 12 ran the observer
and CPUs 14 and 15 ran the server. The entire profile took 1.54 seconds.
The incremental release build took 8.20 seconds separately.

| Median                  | Native snapshot cut |
|-------------------------|---------------------|
| Open and record cut     | 15.00 ms            |
| Scan and write IPC      | 3.55 ms             |
| External verified drain | 83.26 ms            |
| Worker peak RSS         | 10.02 MiB           |

The worker CPU median rounded to 0.00 seconds at GNU time's 0.01-second
resolution. Ten measured workers verified 40,960 ordered rows and produced
identical Arrow IPC digests. Each independent event trace shows three row
changes and their XID commit within a contiguous 613-byte binary log span
starting at that worker's captured offset. An untimed control read the
position and opened the view as independent steps. A write between those
steps appeared in that view, demonstrating the race that the global read
lock closes.

[Raw observations and source hashes](evidence/native-release.json) ·
[Build identity](evidence/build.json) ·
[Host CPU topology](evidence/host-cpu.json) ·
[Fixture SQL](evidence/fixture.mysql.txt) ·
[SQL rows before the cut](evidence/oracle-before.tsv) ·
[SQL rows after the commit](evidence/oracle-after.tsv) ·
[First committed event trace](evidence/binlog-run-0.tsv)
