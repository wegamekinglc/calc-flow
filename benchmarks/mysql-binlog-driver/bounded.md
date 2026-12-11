# Bounded raw MySQL binlog probe

This standalone feasibility probe reads MySQL 8.4 file-position dumps over
verified TLS. It uses the pinned `mysql_common` SSL, authentication and
binlog command encoders, and Tokio Rustls for the connection. It negotiates
classic protocol and `caching_sha2_password`. The fixture uses a dedicated
CA, a matching loopback IP certificate, and a fresh account that requires TLS.
The probe exercises full and cached authentication and checks rejection for
a wrong server name and an untrusted CA.

The decoder reads the four-byte packet header before allocating a payload,
then checks the sequence and the 256 KiB physical-payload budget. It accepts
one physical frame per packet. Packet progress survives cancellation during
either the header or the body. The probe returns a terminal error for a
continuation packet, malformed status or length, invalid CRC32, and unexpected
binlog positions. It verifies the initial synthetic rotation and v4 format
descriptor before reading the compressed transaction.

The raw reader checks the Zstandard envelope's field types, field lengths,
decoded-byte declaration, payload length, and end marker. It fingerprints an
admissible raw payload under its 64 KiB advertised decoded-byte limit. The
oversized fixture contains 128 independently verified rows with 4 KiB values.
The probe rejects the frame from its metadata before creating an inflater or
exposing its raw body. It also drops a pending idle read and checks that MySQL
removes the dump session from its process list. A 250 ms heartbeat gives the
server a bound on when it will first try to write again.

This probe leaves connector registration untouched. A production reader
still needs an actual output cap during decompression, limits across all
events in a transaction, table-map retention and recovery, and proof for
rotation and GTID restart. Transport fragmentation, unverified TLS, and
authentication plugin switches are outside the proof.

## Production decoder prerequisite

The first decoder slice can take one admitted Zstandard payload and return
exact bytes under a measured output limit. Start with a real MySQL fixture
whose compressed bytes and decoded length are independently verified.
Add failing tests for a false advertised length, trailing or concatenated
frames, a truncated frame, and a window or actual output beyond the budget.
The pinned Zstandard APIs can check the compressed frame extent and
constrain the decode window. Meter emitted bytes through the decode loop
and check the final count before parsing any binlog event.

The [bounded expansion profile](bounded-zstd.md) covers that decoder slice
and verifies exact output from a MySQL fixture. The next step is to validate each decompressed event length before constructing
its event representation. Bound the table map cache, total decoded bytes,
row count and event count across a transaction. Publish data and the cursor
at the admitted XID, and exercise cancellation and reconnect from the last
committed cut. Rotation, GTID restore, DDL invalidation, and streamed or
fragmented transactions each need an explicit admission and recovery policy.

## Fixed absolute profile

The case reads one fixture transaction of 16 rows with 1 KiB values. A
separate SQL readback checks every committed row, and the original MySQL
driver verifies all decoded insert images and the committed file position
on these fixed-size fixtures. The timed path starts at TCP setup and ends
at verified TLS and raw envelope admission with a CRC32 payload fingerprint.
The oversized rejection and cancellation proofs run once before the warmup.
The [fixed plan](bounded-plan.json) calls for one warmup and ten samples
using cached fast authentication, with a 120-second acquisition budget.
CPU and peak RSS cover the whole worker, including fixture setup, oracle
verification and idle cancellation. The collector owns the worker process
group and settles it on timeout, SIGTERM, or SIGINT.

## Reproduce

Start a disposable MySQL 8.4 TCP listener on IPv4 loopback, set up binary
logging with CRC32 and complete row images and metadata, and require secure
transport. [The TLS setup script](setup-tls.sh) creates the fixture CA and
the server certificate. Configure the server to use the generated files in
the `mount` directory. Create the `calcflow` database before applying
[the account SQL](bounded-account.mysql.txt). Use a fresh account invocation for
each run so full authentication is still observable.

Set `CALC_FLOW_MYSQL_BINLOG_TEST_URL` to the disposable account on the
listener and include `prefer_socket=false`. Point
`CALC_FLOW_MYSQL_BINLOG_CA` to the public fixture CA file. Run from the
repository root with Rust 1.95 and Python.

```bash
CARGO_TARGET_DIR=target/mysql-binlog-benchmark cargo build --release --locked \
  --manifest-path benchmarks/mysql-binlog-driver/probe/Cargo.toml
timeout 120s python -m scripts.benchmark_mysql_bounded_binlog \
  --binary target/mysql-binlog-benchmark/release/calc-flow-mysql-binlog-driver-probe \
  --cpu 16 --output target/benchmark-results/mysql-bounded-binlog/profile
```

The complete benchmark suite runs this profile at 06:00 and 18:00
Asia/Shanghai. It runs the locked standalone Rust tests and collector
lifecycle tests before measurement. When two CPUs are available, the
observer and worker use separate CPUs. Raw observations, artifact
identities, and logs are retained for 90 days.

## Local release result

MySQL 8.4.13 ran on CPUs 14–15, the probe on CPU 16, and the observer on
CPU 21. The optimized incremental build took 6.25 seconds. The acquisition
took 1.78 seconds. The ten samples verified the same 16-row transaction in
each replay.

| Metric                               |   Result |
|--------------------------------------|---------:|
| Raw admission median                 | 16.85 ms |
| Raw admission p95                    | 27.20 ms |
| Worker CPU, including proof          |    20 ms |
| Worker peak RSS, including proof     | 9.28 MiB |
| Admitted event bytes                 |      298 |
| Admitted declared decoded bytes      |   18,790 |
| Rejected event bytes                 |      731 |
| Rejected declared decoded bytes      |  542,822 |
| Idle dump removal after local drop   |   470 ms |

The archived result includes full authentication, distinct verification failures
for a wrong certificate name and an untrusted CA, exact SQL and driver
row readback, and rejection before transaction expansion.

[Raw samples](evidence/bounded/raw.json) · [Provenance](evidence/bounded/provenance.json) · [Summary](evidence/bounded/summary.json)

## Review rerun

The release build of `ea28299d` completed the same ten-sample absolute
profile. The median was 5.08 ms and p95 was 8.72 ms. The worker used 30 ms of
CPU and 9.57 MiB of peak RSS, including the fixture and wire proofs.
Acquisition took 1.27 seconds after a 5.61-second incremental build.

TLS used full authentication on the fresh connection and cached fast
authentication during every timed replay. The oracle verified a 298-byte
admitted event with an 18,790-byte decoded declaration and a 735-byte
rejected event with a 542,822-byte declaration. MySQL removed the idle
dump session 468 ms after the reader closed. The timeout and SIGTERM
collector tests both verified termination of an uncooperative worker.

[Raw review samples](evidence/bounded-reviewed/raw.json) · [Provenance](evidence/bounded-reviewed/provenance.json) · [Summary](evidence/bounded-reviewed/summary.json)

## Fixture privilege verification

MySQL 8.4.13 accepted the exact account fixture on `250cd469`. The account
holds `CREATE`, `DROP`, `INSERT`, and `SELECT` on its single fixture
table. Its global grants cover replication and the session compression
setting. Both binlog and SQL connections use the same account, so the idle
probe can inspect its own dump thread. The live verification used full
authentication once and fast authentication on all ten sampled replays.

[Observed grants](evidence/bounded-least-privilege/grants.txt) · [Raw verification](evidence/bounded-least-privilege/raw.json) · [Provenance](evidence/bounded-least-privilege/provenance.json)
