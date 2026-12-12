# Connector comparisons

Run the three-engine Kafka comparison or list the directional connector
inventory from the repository root:

```bash
python benchmarks/connectors/run.py matrix
cargo build --release --locked -p calc-flow-connectors --features kafka \
  --example connector_benchmark
python -m pip install -r benchmarks/connectors/requirements.txt
export CALC_FLOW_BENCH_BIN="$PWD/target/release/examples/connector_benchmark"
export KAFKA_HOME=/path/to/kafka_2.13-3.9.0
export JAVA_HOME=/path/to/java-21
export ARROYO_BIN=/path/to/arroyo
export RW_BIN=/path/to/risingwave
python benchmarks/connectors/run.py kafka --output target/connector-kafka
```

The Kafka profile requires Linux with `taskset`. It checks Kafka 3.9.0,
Arroyo 0.16.0 and RisingWave 3.1.2 (`f9581c23da`) before running. Use
the Calc Flow binary built from the checkout under test. The CLI records
that checkout and the binary SHA-256. Where a RisingWave distribution links
a shared Python library, include the library directory in `LD_LIBRARY_PATH`.
The run starts a disposable loopback KRaft broker on 29392–29393 and a
RisingWave SQL listener on 14566 (`RW_PORT` can override the latter).
Each run requires a fresh output directory. Broker data and engine state
are temporary. Logs, JSON results, usage samples and the Markdown result
table remain in the output directory.

## Kafka fixture and measurement

- One physical input topic holds deterministic 256-byte JSON values carrying
  a unique integer ID, timestamp, price, symbol and padding. The producer
  preloads all rows and checks equal end offsets across 24 input partitions.
  The projection keeps only the ID. Each engine reads from the beginning
  and writes its own four-partition output.
- The defaults use 240,000 messages and four workers. Set `--rows` to a
  multiple of 24. Set `--engines` to a comma-separated subset or an
  alternative order for paired repeats. Default CPU masks are 16–23
  (engine), 0–11 (broker) and 12–15 (observer). Override with
  `--engine-cpu`, `--broker-cpu` and `--observer-cpu` using disjoint
  available CPU lists. Memory is sampled without a common RSS hard cap.
  RisingWave additionally uses its 8 GiB internal budget.
- Full drain starts at engine launch and stops when the external observer
  sees the final expected ID. First visible is launch to the first nonempty
  observer sample. `--timeout` limits each engine's observation budget.
  `--window-seconds 300` selects a sustained window after checkpoint and
  visible-output observations. Preload enough rows to preserve backlog
  through the window. An exhausted input before the window is incomplete.
  First-visible and drain are wall-clock measures. Preloaded fixtures
  do not supply a per-message publish-to-consume latency.
- The observer reads with Kafka `read_committed`, validates that each row
  contains the projected integer ID, and checks its range and uniqueness.
  Full drain requires all expected IDs and a full contiguous prefix in
  each input partition. Window results retain the observed prefix and
  remaining IDs. Sampled CPU is process-tree CPU seconds per elapsed
  sample interval. RSS sums the tree at each sample. Observer and broker
  usage are reported separately from the engine.
- Calc Flow uses fixed JSON, 1,024 ready messages, fetch backoff 50 ms,
  a 65,536 KiB fetch queue, 8,000,000 rows per shard per epoch, and
  transactional NDJSON batches plus per-shard ledger/checkpoints. Arroyo
  emits one JSON row per record and uses a transactional sink and global
  checkpoints. RisingWave emits one JSON row per record through an
  append-only Kafka sink with Hummock persistence. Observer isolation
  cannot add transactional guarantees to that sink. Each engine requests
  five-second checkpoint scheduling. These are connector stack comparisons
  with different record encodings and visibility semantics.

## Other connector directions

[The machine-readable matrix](matrix.json) lists the eligible pairs,
bridge-based paths, and current blockers. PostgreSQL CDC and MySQL query
polling are separate cases. ClickHouse output is comparable between Calc
Flow and RisingWave. Pull HTTP and WebSocket are comparable between Calc
Flow and Arroyo with a common response or frame fixture. A missing
connector is reported as unsupported. A missing service, adapter or
equivalent fixture is reported as blocked. See the
[Calc Flow connector guide](../../docs/table-engine/connectors/README.md),
[RisingWave inventory](https://risingwave.com/connectors/),
[Arroyo inventory](https://doc.arroyo.dev/connectors/) and
[Arroyo Debezium documentation](https://doc.arroyo.dev/connectors/postgres/).

Database profiles outside the built-in ClickHouse sink case require deployment-specific adapter commands. Run
`run.py <scenario> --output <directory>` for machine-readable blockers,
or supply `--adapters adapter.json` (finite drain only). The JSON has
`scenario` and an `engines` object keyed by engine name. For each engine
provide `version`, `encoding`, `durability`, `delivery`,
`resource_boundary`, a `run` argument array and an optional `prepare`
argument array. Commands run in separate directories in serial order under
the selected engine CPU mask. They receive `CONNECTOR_FIXTURE` (shared
NDJSON fixture), `CONNECTOR_ROWS` and `CONNECTOR_WORKDIR`. Prepare may
load data outside the timer. Each adapter phase runs in its own process group.
Commands must keep their children in that group and finish them before exiting.
A surviving child fails the phase. Timeouts and exceptions clean up the whole
group. Run must execute the declared connector
path and write a newline-delimited `{"id": integer}` for each observed
output ID, exiting once the destination's declared visibility boundary is
verified. Diagnostics belong on stderr. Deployments must include resource
costs of external services or identify them in `resource_boundary`. The
shared harness measures the adapter process tree and validates projected
IDs. The external adapter mode also works with the built-in local scenarios when comparing alternative deployments.

## Local HTTP, WebSocket and Parquet

Build the native Calc Flow adapter and use the same runner from the repository
root. Set the engine binaries as in the Kafka section.

```bash
cargo build --release --locked -p calc-flow-connectors \
  --features clickhouse,file,http,websocket --example local_source_benchmark
export CALC_FLOW_LOCAL_BENCH_BIN="$PWD/target/release/examples/local_source_benchmark"
python benchmarks/connectors/run.py http-poll --rows 2400 --output target/connector-http
python benchmarks/connectors/run.py websocket --rows 2400 --output target/connector-ws
python benchmarks/connectors/run.py file-source --rows 2400 --output target/connector-file-in
python benchmarks/connectors/run.py file-sink --engines calcflow,risingwave \
  --rows 2400 --output target/connector-file-out
export CLICKHOUSE_BIN=/path/to/clickhouse
python benchmarks/connectors/run.py clickhouse-sink --rows 2400 --output target/connector-ch
```

The input contains the same fixed-width JSON records as the Kafka comparison.
HTTP returns at most 128 NDJSON rows per poll, with 50 ms requested cadence on
both engines. Each run starts a new loopback fixture. WebSocket sends one JSON
record per text frame after the handshake, with compression disabled. These
ingress scenarios have no historical replay and use an ID-only observation sink.

The file fixture converts the same rows to shared Snappy Parquet parts of at most
8,192 rows. Calc Flow and Arroyo read these parts through their native connectors. RisingWave reads
through the opt-in POSIX file connector. Its file-source observation reads a
Hummock-backed table over SQL after the full input is visible. The file-sink
case projects the ID to a fresh local directory through each native file sink.
The verifier reads published Parquet parts and excludes staging paths. Calc Flow
publishes its ordinary sink epoch on close, Arroyo publishes on checkpoint after
file rollover, and RisingWave uses its append-only file sink. The comparison
checks a clean finite drain and does not exercise crash recovery.

The ClickHouse sink case uses one disposable loopback ClickHouse 26.8.61.11
instance per engine. Both engines read the same Parquet fixture and append the
projected ID to a fresh MergeTree. Calc Flow uses HTTP JSONEachRow and RisingWave
uses RowBinary. The observer queries the target after it reaches the expected
row count. ClickHouse starts before the clock and uses the fixture CPU mask.
Engine CPU and RSS exclude the database server.

All local profiles run one engine at a time. Run RisingWave profiles serially
because its single-node mode reserves internal service ports. Fixture generation and server
startup happen before the clock starts. The clock covers engine startup and
projected ID visibility through the adapter, including any file publication and
extraction. First visible can coincide with full drain for batch observers.
The observer waits 50 ms between polls, in addition to time spent sampling
process-tree CPU/RSS and validating records. It records first and last accepted
ID timestamps with a monotonic clock at validation. A run passes after the
adapter process group exits and all output records have been checked.
Engine resource samples include
adapter processes but exclude the fixture and the verifier. `--broker-cpu`
pins the network fixture in these profiles. `--window-seconds` is Kafka-only.
For a shorter timeout or a different CPU budget, use the same CLI flags as Kafka.
The output retains `configuration.json` with fixture and binary hashes, engine
logs, `ids.ndjson`, `usage.csv`, and JSON and Markdown result tables. Missing,
duplicate and out-of-range IDs fail the run.

Run the focused observer regressions with
`python benchmarks/connectors/test_external.py`.

## Recorded validation

Two 240,000-row full drains passed on the same WSL2 host
(i9-13900HX, 32 guest logical CPUs, 31 GiB RAM) with a fresh Kafka broker
per round. Every engine returned all IDs with zero duplicates in each
round. These short measurements include startup and checkpoint visibility.

| Engine     | Drain seconds (round 1 / 2) | First visible seconds (round 1 / 2) | Unique ID/s (round 1 / 2) | Peak RSS MiB (round 1 / 2) |
| ---------- | --------------------------: | ----------------------------------: | ------------------------: | -------------------------: |
| Calc Flow  |                 8.01 / 8.21 |                         7.41 / 7.41 |           29,956 / 29,236 |            189.13 / 189.10 |
| Arroyo     |                9.81 / 13.01 |                        9.81 / 13.01 |           24,457 / 18,440 |            345.61 / 337.58 |
| RisingWave |                 7.61 / 6.81 |                         7.41 / 6.81 |           31,541 / 35,254 |            500.96 / 513.43 |

The [first](evidence/kafka-wsl-run-1.json) and
[second](evidence/kafka-wsl-run-2.json) machine-readable results include CPU,
record counts, payload bytes, and per-partition prefixes. These observations
describe the short full-drain workload.


## Recorded non-Kafka validation

Serial 24,000-row finite drains on the same WSL2 host use the default CPU
masks. Each passing run produced every expected ID exactly once. First-visible
and drain time measure when the observer validates the first and last IDs.
The 50 ms polling interval and time spent processing each poll contribute to
visibility delay. These short runs include engine start and any publication
or SQL extraction, and can yield few CPU/RSS samples. [Raw result records](evidence/local-wsl-results.json)
include the configuration and separate fixture and binary SHA-256 digests.

| Scenario | Engine | First visible (s) | Drain (s) | Unique ID/s | Sampled CPU (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| http-poll | Calc Flow | 0.05 | 11.04 | 2,174 | 0.23 | 12.89 |
| http-poll | Arroyo | 0.87 | 10.08 | 2,381 | 0.40 | 221.44 |
| websocket | Calc Flow | 0.05 | 0.11 | 225,977 | 0.04 | 12.52 |
| websocket | Arroyo | 0.72 | 0.92 | 26,051 | 0.23 | 214.41 |
| file-source | Calc Flow | 0.05 | 0.10 | 234,798 | 0.00 | 2.09 |
| file-source | Arroyo | 0.72 | 0.82 | 29,264 | 0.22 | 229.38 |
| file-source | RisingWave | 10.87 | 10.92 | 2,198 | 0.93 | 314.45 |
| file-sink | Calc Flow | 0.15 | 0.20 | 117,169 | 0.31 | 75.94 |
| file-sink | RisingWave | 5.84 | 5.90 | 4,071 | 1.16 | 318.28 |
| clickhouse-sink | Calc Flow | 0.31 | 0.36 | 66,284 | 0.06 | 46.34 |
| clickhouse-sink | RisingWave | 10.91 | 10.96 | 2,189 | 0.44 | 281.07 |

The pinned Arroyo filesystem sink left its output in `__in_progress` after
the bounded file source and sink tasks finished. The verifier saw no published
rows in 45 seconds. Reproduce with `file-sink --engines arroyo --rows 24000
--timeout 45` and a fresh output directory. A comparable Arroyo run needs a
source and checkpoint boundary that publishes the Parquet files.

PostgreSQL 18.7 with `wal_level=logical` and MySQL 8.4.13 with row binlogging
started in isolated loopback data directories, and both returned the two probe
rows. RisingWave 3.1.2 failed to create the native CDC source and JDBC sink for
each database with the tested binary distribution and Java 21. The JDBC
probe reported `NoClassDefFoundError: com/risingwave/java/binding/Binding`.
PostgreSQL and MySQL snapshot comparisons also require a bounded initial
backfill boundary. Arroyo's database CDC and JDBC-bridge cases need external
Debezium or Kafka Connect processes. The support matrix records these
deployment requirements separately from source-mode differences.

The [database probe records](evidence/local-database-probes.json) preserve the SQL errors.

## Scheduled benchmark suite

The complete suite includes the `connectors` shard at 06:00 and 18:00
Asia/Shanghai (22:00 and 10:00 UTC). The catalog expands every scenario in
`matrix.json` against Calc Flow, Arroyo and RisingWave. Kafka drains the same
24,000-record fixture per engine; the finite local profiles use 2,400 records.
Every measured case runs twice with independent fixture state, disjoint CPU
masks and the same budget for all engines on that runner. The runner needs at
least three logical CPUs. The archive records the masks, configuration, ID
evidence, timings, engine CPU/RSS, engine and broker logs, and peer encoding
and durability. Existing paired release comparisons retain their own
regression rules. Connector results are candidate coverage and same-runner
peer references until a compatible historical adapter baseline is available.

The workflow installs the pinned Python dependencies and checksum-verified
Kafka, Arroyo, RisingWave and ClickHouse distributions, uses hosted Java 21,
and builds the Calc Flow Kafka and local connector executables in release mode.
RisingWave's Linux distribution uses a managed Python 3.12 shared library.
With the same tool variables as the standalone CLI, reproduce the shard with:

```bash
python -m scripts.benchmark_suite connectors \
  --baseline-sha "$(git rev-parse origin/main)" \
  --candidate-sha "$(git rev-parse HEAD)" \
  --output target/benchmark-results/connectors
```

The consolidated table includes unsupported capabilities and explicit
deployment blockers, with no timings for those rows. Missing dependencies for
a scheduled runnable case and actual execution failures fail the suite.
PostgreSQL and MySQL profiles still need benchmark-specific database fixtures,
native Calc Flow adapters and ID validation. Matched peer runs need the
RisingWave Java connector distribution and, where applicable, a measured
Debezium or Kafka Connect bridge. ClickHouse query source and PostgreSQL/MySQL
query polling have no matching peer and still lack scheduled single-engine
fixtures. Arroyo Parquet sink remains blocked on publishing the finite fixture;
Calc Flow and RisingWave Parquet sinks run on the regular schedule.

The scheduled launcher owns the connector process tree on Linux. On timeout
or cancellation, it adopts and reaps orphans even when an adapter created a
separate session. It gives owned children time to terminate, then kills any
remaining children. The run log records cleanup outcomes and a launcher that
exits with live descendants fails the case.

To exercise cancellation against the real Kafka fixture, keep the same Kafka
and Calc Flow binary variables set and reserve ports 29392 and 29393:

```bash
CONNECTOR_KAFKA_CLEANUP_TEST=1 python -m unittest \
  scripts.test_benchmark_connector_cleanup.KafkaCleanupTests
```
