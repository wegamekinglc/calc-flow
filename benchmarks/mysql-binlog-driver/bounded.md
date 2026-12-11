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

## Fixed absolute profile

The case reads one fixture transaction of 16 rows with 1 KiB values. A
separate SQL readback checks every committed row, and the original MySQL
driver verifies all decoded insert images and the committed file position
on these fixed-size fixtures. The timed path starts at TCP setup and ends
at verified TLS and raw envelope admission with a CRC32 payload fingerprint.
The oversized rejection and cancellation proofs run once before the warmup.
The [fixed plan](bounded-plan.json) calls for one warmup and ten samples,
with a 120-second acquisition budget. CPU and peak RSS cover the whole
worker, including fixture setup, oracle verification and idle cancellation.

## Reproduce

Start a disposable MySQL 8.4 TCP listener on IPv4 loopback, set up binary
logging with CRC32 and complete row images and metadata, and require secure
transport. [The TLS setup script](setup-tls.sh) creates the fixture CA and
the server certificate. Configure the server to use the generated files in
the `mount` directory. Create the `calcflow` database before applying
[the account SQL](bounded-account.sql). Use a fresh account invocation for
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
Asia/Shanghai and retains raw observations, artifact identities, and logs
for 90 days.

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
