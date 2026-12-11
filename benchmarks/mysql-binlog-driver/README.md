# MySQL binlog driver validation

This standalone probe uses Calc Flow's MySQL driver version with its opt-in
binlog feature. It connects to a disposable MySQL 8.4 instance over loopback and
writes exclusively to its own synthetic InnoDB table.

The probe tests the binlog contract through file positions:

- An open transaction yields no row or XID events during a 400 ms observation
  window, and the server's binary log position stays at the starting cut.
- Closing the replica after its first row event and before its XID, then
  reopening at the starting cut, replays the insert, update, and delete in
  order. All available row-image columns are present, including an
  unsigned 64-bit key at its maximum value.
- Starting a new replica at the committed XID position emits only the later
  committed transaction. The independently queried server position agrees with
  that XID. The probe then rejects the fixture's schema change on its explicit
  query event, leaving the last accepted cut at the preceding XID.
- A privileged client can set session transaction compression with global
  compression off. The compressed benchmark observes the original wire frame,
  the larger advertised decoded size, the decompressed row events, and the XID.

## Bounded source prerequisite

In `mysql_async 0.37.1`, `BinlogStream::poll_next` calls
`TransactionPayloadEvent::danger_decompress` before returning the transaction
payload event to the caller. The implementation in `mysql_common 0.37.3`
allocates from the payload's advertised decoded size. Consequently, Calc Flow
would receive the event too late to enforce a decoded-byte budget. A wire-size
limit and a check of global transaction compression cannot impose that budget.
MySQL permits a privileged writer to enable compression for its session and
serves already-compressed historical payloads in compressed form.
[Async driver stream source](https://docs.rs/mysql_async/0.37.1/src/mysql_async/conn/binlog_stream/mod.rs.html)
[Decoder source](https://docs.rs/mysql_common/0.37.3/src/mysql_common/binlog/events/transaction_payload_event.rs.html)
[MySQL transaction compression](https://dev.mysql.com/doc/refman/8.4/en/binary-log-transaction-compression.html)

Production registration depends on a transport that exposes the raw frame and
its length before allocating the decoded body. The transport also needs
verified bounds for packet reassembly, table-map retention and open
transactions, plus observable cancellation of an idle reader. The probe
establishes neither GTID resume nor restart across a file rotation.

The [bounded raw transport probe](bounded.md) verifies the packet, TLS,
and transaction envelope admission boundaries on the same server family.

## Benchmark scope

The [fixed plan](plan.json) uses one warmup and ten recorded replays of each of
two committed transactions. Each contains 256 inserts, 256 updates, and 256
deletes of deterministic short strings. The timed interval includes connecting,
starting a file-position dump and decoding through XID. Fixture writes,
disconnect, and oracle comparison are outside each sample.

The ordinary SQL path independently reads the complete inserted and updated
rows before the transaction commits, and confirms that deletion leaves the
table empty. The probe verifies every decoded before and after image against
those values, preserving the three operation groups and allowing server row
order to vary within each group. Each sample's cut also has to match
`SHOW BINARY LOG STATUS`. The plain and compressed cases characterize one
driver. Their absolute latencies give no comparison with a Calc Flow CDC
connector.

## Reproduce

Start a dedicated MySQL 8.4 fixture database named `calcflow` on IPv4 loopback
with binary logging and `ROW` format, `FULL` row image and metadata, and global
transaction compression off. The isolated test account must be able to create
and modify the fixture table, start binlog replication, and enable transaction
compression in its own session. Set `CALC_FLOW_MYSQL_BINLOG_TEST_URL` to its URL
with `prefer_socket=false`. Use a fresh server without unrelated writers or
replicas. The probe refuses an existing table with the fixture name.

Run from the repository root with Rust 1.95 and Python, using the locked
standalone crate.

```bash
CARGO_TARGET_DIR=target/mysql-binlog-benchmark cargo build --release --locked \
  --manifest-path benchmarks/mysql-binlog-driver/probe/Cargo.toml
timeout 120s python -m scripts.benchmark_mysql_binlog_driver \
  --binary target/mysql-binlog-benchmark/release/calc-flow-mysql-binlog-driver-probe \
  --output target/benchmark-results/mysql-binlog-driver/profile
```

The complete benchmark suite runs the same probe at 06:00 and 18:00
Asia/Shanghai in an isolated MySQL service. The job archives each raw sample,
summary, build log, and source and executable hashes.

The [current MySQL 8.4.13 evidence](evidence/review/README.md) includes raw
observations, executable and source hashes, and the absolute timing summary.
The [original run](evidence/README.md) is retained with its own source identity.
