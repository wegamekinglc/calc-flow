# Bounded MySQL committed changes probe

This standalone profile begins at an already captured binlog file position.
It verifies the TLS and raw envelope from the [raw transport probe](bounded.md)
and expands a single, admitted Zstandard frame under the
[window and output budgets](bounded-zstd.md). MySQL checksums the outer
compressed event. Inner compressed events carry their own lengths.
[MySQL binary log checksum behavior](https://dev.mysql.com/doc/refman/8.4/en/replication-options-binary-log.html#sysvar_binlog_checksum)

The inner decoder checks each v4 event length against the remaining admitted
bytes before it parses the event. It accepts a literal `BEGIN` and row events
with full images for one fixed `calcflow` table. The table has a visible
unsigned 64-bit primary key and a visible, non-null UTF-8 text column. It
checks table names, column shapes, metadata and map IDs. The transaction holds
at most one active table map, 256 inner events, 64 changes and 256 bytes per
text image. The scope includes complete compressed transactions within the
64 KiB decoded limit.

Inserts and deletes carry one image. Updates carry a before and after image
and preserve wire order. The gate returns typed changes with the physical
outer position only after the final, well-formed XID. Ordinary DDL, unknown
events, missing maps, and incomplete or oversized transactions are rejected.
The probe tests a real transaction prefix with the XID removed, discards
that gate and replays from its unchanged position. It also verifies that a
separate 65-row transaction leaves the previous cursor intact. The fixture
creates the table and checks that replaying from that DDL cut fails.

The standalone probe owns an in-memory cursor. Production CDC still
requires durable acknowledgement, full snapshot and log handoff, general
schema mappings, rotation and a recovery policy.

## Fixed profile

The [plan](bounded-changes-plan.json) uses one warmup and ten absolute
replays of the same 24 changes, with eight inserts, eight updates and eight
deletes. SQL readback checks both populated row images and the final empty
table. The pinned binlog driver's independent replay verifies ordered images
and the commit position. The bounded gate verifies the same type, values,
order, exact position and digest on every sample.

The inner latency includes scanning, typed images and the XID gate after
Zstandard expansion. The end-to-end latency begins before TCP setup and
includes TLS, bounded expansion and the same XID gate. Setup, oracle and
negative controls are outside these per-sample timers. The acquisition is
limited to 120 seconds. The complete suite runs this case daily at 06:00 and
18:00 Asia/Shanghai with a dedicated MySQL instance and retains its raw
observations.

Use the same service and TLS setup as [the raw transport](bounded.md).
Create the account using [the changes profile grants](bounded-changes-account.mysql.txt).
These grants additionally allow updates and deletes on the single fixture
table. Run the locked build and select the new profile.

```bash
timeout 120s python -m scripts.benchmark_mysql_bounded_binlog \
  --binary target/mysql-binlog-benchmark/release/calc-flow-mysql-binlog-driver-probe \
  --cpu 16 --profile changes --output target/benchmark-results/mysql-bounded-binlog/changes
```

## Local release result

MySQL 8.4.13 ran on CPUs 14–15, the worker on CPU 16 and the observer
on CPU 21. The ten replays verified all 240 changes at the same outer XID
cut. The admitted transaction contained 2,169 decoded bytes. The fixed
acquisition took 0.92 seconds after a 3.74-second incremental release build.

| Measurement                                  |  Median |      p95 |
|----------------------------------------------|--------:|---------:|
| Inner event scan through committed changes   | 5.71 µs | 10.51 µs |
| Verified TLS through committed changes       | 6.69 ms |  7.66 ms |

The full worker used 20 ms CPU and a peak RSS of 8.32 MiB, including
the fixture and independent oracles. The drop-and-replay and 65-row
controls retained their previous cursors. Real DDL failed at its captured
position. The idle dump disappeared 475 ms after the reader closed.

[Raw samples](evidence/bounded-changes/raw.json) · [Provenance](evidence/bounded-changes/provenance.json) · [Summary](evidence/bounded-changes/summary.json)
