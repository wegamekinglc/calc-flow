# Unified benchmark suite

[Documentation](README.md) / 5.2 Benchmark suite

The suite reports complete workloads and repeated base/head comparisons.
`.github/workflows/benchmark-suite.yml` runs independently of regular CI at
06:00 and 18:00 Asia/Shanghai every day (22:00 and 10:00 UTC), and also supports
manual runs. Regular Linux and Windows CI retain unit tests and coverage gates.
Benchmark and performance support script tests, warm-stream scenario tests, and
performance controller tests run in this scheduled workflow. Supplemental SQL
adaptive tuning experiments run only by manual dispatch from `benchmarks.yml`;
they are not required suite shards.

The catalog preparation job runs script tests with only the Python standard
library. It checks that ordinary pytest commands cover the benchmark
correctness modules. After installing the locked dependencies and candidate
wheel, `engines-100` checks the engine adapters, cross-section order and
rolling indicators. The `warm-10` shard checks warm scenarios, decay, P3 and
the Issue 406 event layout. The connector shard checks the external observer
and finite ClickHouse timing fields with local fixtures. A preparation failure
skips builds and measurements. The summary then reports missing shards and
leaves performance unresolved.

RisingWave isolation checks run during preparation. Its comparison support tests
run once in `warm-10`, using a separate environment from
`benchmarks/risingwave/requirements.lock` and the candidate wheel. Required
imports are checked before test discovery so missing dependencies fail rather
than skip the module. These tests use fixtures and mocked service lifecycles;
they do not start RisingWave or collect new performance samples.

On this page:

- [Feature measurement scope](#feature-measurement-scope)
- [Complete inventory](#complete-inventory)
- [Native Array interfaces](#native-array-interfaces)
- [Inputs, correctness and timing boundaries](#inputs-correctness-and-timing-boundaries)
- [Streaming operator examples](table-engine/benchmarks.md#streaming-operator-examples)
- [Single-batch cross-section order](table-engine/benchmarks.md#single-batch-cross-section-order)
- [Report operator comparisons](#report-operator-comparisons)
- [ASOF settlement measurements](table-engine/benchmarks.md#asof-settlement-measurements)
- [Join materialization measurements](table-engine/benchmarks.md#join-materialization-measurements)
- [Revision comparisons and regression gate](#revision-comparisons-and-regression-gate)
- [Standalone paired measurements](#standalone-paired-measurements)
- [Reports and failure behavior](#reports-and-failure-behavior)
- [Local reproduction](#local-reproduction)
- [Performance-plan diagnostics](#performance-plan-diagnostics)

The scheduled MySQL bounded binlog profile runs a standalone TLS probe for
raw transaction admission. The isolated fixture verifies both a permitted
Zstandard frame and an oversized advertised decoded payload against SQL and
the existing binlog driver before recording absolute latency.
The companion expansion profile independently verifies the complete decoded
bytes and records Zstandard decode time separately from the complete replay.
See [the raw MySQL profile](../benchmarks/mysql-binlog-driver/bounded.md) and
[the bounded Zstandard profile](../benchmarks/mysql-binlog-driver/bounded-zstd.md).
The committed changes profile verifies inner row images and an XID-gated
file position against independently observed MySQL changes.
See [the committed changes profile](../benchmarks/mysql-binlog-driver/bounded-changes.md).

The [finite MySQL connector profile](../benchmarks/connectors/batch_mysql/README.md)
uses a separate MySQL 8.4 service and verifies native Arrow results against
an independent SQL query. It reports absolute verified-drain times and
retains the fixture, raw samples and executable provenance in
`benchmark-batch-mysql-*` artifacts.

## Feature measurement scope

The complete inventory below belongs to scheduled or explicitly requested broad
measurements. Feature development follows
[AGENTS.md verification](../AGENTS.md#verification): select at most five
representative cases tied to the changed code, necessary controls, or known
regressions. Choose the smallest relevant inputs rather than a matrix of every
size, type, mode, and checkpoint state.

Record the case rationale, comparison revisions, fixed sample counts, and total
wall-clock budget before execution. The default is ten minutes across the
selected cases, including setup, restore, preflight, warmup, oracle checks, and
process lifecycle costs; estimate builds separately. Reuse the existing harness
and retain its correctness, resource, statistics, and provenance requirements.
When the budget or environment prevents a valid conclusion, settle owned
processes and report the limits. Do not automatically enlarge the test set,
increase samples, or repeat attempts to obtain a favorable result.

Count each workload as a case; an atomic acceptance set is not one selection.
For example, `plan_end_to_end` defines a six-case acceptance set. A focused
subset reports per-case results; the set's aggregate and acceptance verdict
apply to complete-set measurements. Do not automatically complete the set to
satisfy its aggregate contract; complete-set measurements retain their scheduled
or explicitly requested broad scope.

An inconclusive comparison cannot establish a gain, equivalence, or a confirmed
regression. Use the maintained regression rule rather than requiring every
interval to exclude the threshold. This scope policy does not change the
scheduled inventory or its verdict calculation.

## Complete inventory

The catalog is executable: `python -m scripts.benchmark_suite catalog` emits
the same 23 shards consumed by the scheduled and manual suite. The Python
matrix includes overhead, small, standard and nightly scales.
The separate engine and warm-state matrices still run every decade
through 10M rows. Dynamic pytest and Criterion inventories preserve
benchmark cases without a second hand-written case list.

The manual `suite-recovery` mode in
[`benchmarks.yml`](../.github/workflows/benchmarks.yml) accepts the `python`,
`engines`, `warm`, `report-operators` and `cross-section-order` wheel shards.
It validates the requested ID against the candidate catalog before downloading
the wheels. The connector shard requires the services and dedicated
`scripts.benchmark_suite connectors` command in the full suite.

The separate [JetStream source profiles](../benchmarks/connectors/jetstream_source/README.md)
report manually triggered checkpoints and the Python project's periodic
interval independently. Each profile checks the broker's durable ACK floor
and every output row.

The [version-pinned S3 Parquet projection](../benchmarks/connectors/batch_s3/README.md),
[streaming row-group recovery](../benchmarks/connectors/stream_s3/README.md),
[transactional output recovery](../benchmarks/connectors/s3_manifest_sink/README.md),
and [multipart staging](../benchmarks/connectors/s3_multipart_sink/README.md)
profiles run in separate matrix jobs on the twice-daily schedule. Each uses a
pinned loopback S3 service. The source profiles check overwrite, deletion, and
managed checkpoint recovery. An external HTTP observer records version IDs,
byte ranges, and response sizes. PyArrow checks the projected IDs and recovered
suffix against the original object fixture. The transactional output profile
drops a successful manifest response and independently reads the committed
part versions. The multipart profile checks recovery after a lost completion
response and archives the XML response from an unrelated upload.

The 10M-row engine and Rust measurements each have a 360-minute job budget.
Other measurement shards have 180 minutes. These budgets include dependency
setup, measurements and artifact retention. All engine tiers retain the complete
case inventory, two rounds of ten samples and the +5% regression gate.

After ref resolution, two independent runners compile the Rust targets in
parallel with the release wheels. Each side uses a separate Cargo target
directory and has up to 360 minutes. Only the Rust measurement waits for
both builds. Its runner checks the same attempt's manifest digests, source
revisions, sealed wheels, common harness, toolchain, Cargo commands, compiled
dependencies and binary hashes before running the four ABBA blocks and
allocation checks serially. Missing or inconsistent artifacts fail the shard.
The other 22 shards can start as soon as the wheels are ready.

The scheduled Kafka wire-format profile compares the same compiled streaming
job over equivalent JSON and Confluent-wire Avro records. An independent
consumer verifies both broker fixtures, including two registered writer IDs.
See the [Kafka Avro benchmark](../benchmarks/connectors/kafka_avro/README.md).

The repository's Actions caches share a 10 GB budget, and GitHub evicts the
least recently used entries past it. The `Actions cache cleanup` workflow runs
30 minutes before each scheduled suite, when a pull request closes, and on
manual dispatch. It deletes caches scoped to closed pull requests. It also
deletes entries a newer cache in the same ref and key family has replaced when
no run has restored them for 24 hours since. Preview a cleanup with
`python -m scripts.prune_actions_caches --repository wegamekinglc/calc-flow --dry-run`.

| Family           | Dimensions                                          | Cases per dimension                                       |
|------------------|-----------------------------------------------------|-----------------------------------------------------------|
| Python           | Overhead 1k, small 10k, standard 100k, nightly 1M   | All collected non-lifecycle pytest benchmarks             |
| Engines          | 10, 100, 1k, 10k, 100k, 1M, 10M rows                | 115 through 10k, 131 at 100k and 1M, 106 at 10M           |
| Report operators | 64k rows, 64 entities, 100 ticks per stream chunk   | 61 Batch, 61 Streaming, 58 Finance-Python                 |
| Cross-section    | 1,280,000 rows, 64 entities, one data event         | Exact-time mean with canonical and disordered ties        |
| Warm streaming   | 10, 100, 1k, 10k, 100k, 1M, 10M history, append 64  | SMA(20), SMA(5) minus SMA(20)                             |
| Warm append      | History 1M, append 1, 4, 16, 64, 640, 6,400, 64,000 | Both indicators, with append 64 shared with depth tests   |
| Rust             | Every `[[bench]]` target in the core crate          | Core, allocation, state/window, Join/ASOF, SQL/DataFusion |
| Lifecycle        | Isolated checkpoint/recovery benchmark              | Minimum 20 rounds for evidence validation                 |

The scheduled connector jobs also verify external publication. The
[streaming Parquet part benchmark](../benchmarks/connectors/stream_parquet_parts/README.md)
compares one part per message with grouped writes in the same checkpoint
epoch. It records paired, independently verified publication results and
retains the raw evidence alongside the scheduled workflow report.

Each Python scale includes nine streaming operator examples, four selected
`Program.execute` cases, and six compiled Batch expression parity cases. The
paired declarations cover native and SQL projection, cumulative average, and
cross-section mean. The Rust `stream_union` target measures native Union
forwarding.

There are 828 engine cases including configured stream variants, 180 report
operator cases, two cross-section order cases and 26 warm cases, in addition
to dynamically discovered cases.
Warm cases use one entity to support one-row appends.
Compare measurements only when entity count, history depth, append size,
and timing boundaries match.

A separate job beside the Rust shard runs the informational connector decode
comparison (`cargo test -p calc-flow-connectors --features kafka --lib perf::
--release -- --ignored --nocapture`). It prints the protobuf and JSON-lines
decode throughput side by side in the step log and uploads
`decode-throughput/run.log` as the `benchmark-decode-throughput-*` artifact.
Its cold Kafka build stays off the Rust shard's timed path, and it carries no
regression verdict.

The [ClickHouse snapshot format profile](../benchmarks/connectors/clickhouse_arrow/README.md)
compares interleaved JSONEachRow and ArrowStream reads of the same bounded
snapshot. It independently verifies all output rows and archives process
CPU, RSS, and response body counts in `benchmark-clickhouse-arrow-*` artifacts.

The [finite ClickHouse profile](../benchmarks/connectors/batch_clickhouse/README.md)
measures an absolute batch collection with independently verified Arrow
output. It records native collection, elapsed time through worker exit
(`worker_exit_seconds`) and elapsed time through Arrow verification
(`verified_drain_seconds`). The `benchmark-batch-clickhouse-*` artifacts retain
raw samples, source and fixture hashes, and process measurements.

The [finite CSV connector profiles](../benchmarks/connectors/batch_csv/README.md)
run in the same schedule. The native profile compares Arrow projection with
full materialization on a shared CSV fixture. The installed Python wheel
profile measures publication through `Program.write_async`. Both verify every
published result independently and upload raw timings and provenance in
`benchmark-batch-csv-*` artifacts.

The [finite NDJSON connector profiles](../benchmarks/connectors/batch_ndjson/README.md)
use the same schedule and Parquet publication boundary. The native profile
compares early JSON column projection with materializing all fields. The
Python profile measures the installed release wheel's public API. Both
retain independent verification results and process measurements in
`benchmark-batch-ndjson-*` artifacts.

The [finite Arrow IPC connector profiles](../benchmarks/connectors/batch_ipc/README.md)
compare projected decode with decoding all columns and measure publication
through the installed Python release wheel. PyArrow verifies both the IPC
input and the published Parquet rows. The jobs retain verified samples,
resource observations, and provenance in `benchmark-batch-ipc-*` artifacts.

| Backend                  | Projection  | Filter      | Group by    | Join        | SMA(20) | Dual SMA | Interval Join |
|--------------------------|-------------|-------------|-------------|-------------|---------|----------|---------------|
| Calc Flow SQL 1T / 4T    | Yes         | Yes         | Yes         | Yes         | Yes     | Yes      | Through 1M    |
| Raw DataFusion           | Yes         | Yes         | Yes         | Yes         | Yes     | Yes      | Through 1M    |
| Polars 1T / 4T           | Yes         | Yes         | Yes         | Yes         | Yes     | Yes      | Through 1M    |
| Native streaming 1T / 4T | Yes         | Yes         | Yes         | Yes         | Yes     | Yes      | Through 1M    |
| TA-Lib                   | Unsupported | Unsupported | Unsupported | Unsupported | Yes     | Yes      | Unsupported   |
| Finance-Python           | Unsupported | Unsupported | Unsupported | Unsupported | Yes     | Yes      | Unsupported   |

| Backend                  | Average     | Argmax 64   | Argmax 256  | Unique 64   | CS mean     | Window sum  | ASOF join   |
|--------------------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|
| Calc Flow SQL 1T / 4T    | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         |
| Raw DataFusion           | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         |
| Native streaming 1T / 4T | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         |
| Finance-Python           | Yes         | Yes         | Yes         | Yes         | Yes         | Unsupported | Unsupported |
| Polars 1T / 4T           | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         |
| TA-Lib                   | Unsupported | Unsupported | Unsupported | Unsupported | Unsupported | Unsupported | Unsupported |

Unsupported operations are explicit cells, not silent dependency skips.
Native streaming measures `join` through the bounded temporal join with the
dimension side seeded at the stream origin and its watermark sealing the quote
time range. Join, ASOF join and window sum all run through 10M rows. Static Join
readiness includes loading the dimension and observing its sealing watermark
before the timer starts or any quote is fed. Its limit permits the dimension
plus one input batch, and the sample rejects retained or evicted quote rows.
ASOF feeds one interleaved batch pair at a time and awaits delivery of every
left row in that pair before feeding the next. Window sum uses ten-second
tumbling windows. These cases retain bounded in-flight state
rather than both complete input streams.
Missing DataFusion, Polars, TA-Lib, or Finance-Python fails its shard. The
Python comparison uses DataFusion 55, pinned in `benchmarks/requirements.lock`.
The Rust runtime uses DataFusion 56.

Finance-Python 0.9.10 runs from commit
`3e33d3e70c3458b4c6dcf76b88df6148229b402c` in a separate Python 3.9
environment. The scheduled engine shards install that commit and pin its build
and runtime dependencies. Its worker checks each timed result against the
untimed warm output with a SHA-256 digest; the parent checks that warm output
against the independent Arrow oracle. The additional native and Finance-Python
rolling and cross-section cases run at every tier through 10M rows. `window_sum`
and `asof_join` have no equivalent Finance-Python operator in this comparison.

## Python execution boundaries

The [execution benchmarks](../benchmarks/README.md#execution-boundaries) time
the first `compute` call on a fresh Runtime, `run` on a prepared native Float32
array graph, and the complete rolling stream lifecycle with late side output.
The first two use the selected scale. The third always consumes 990 accepted
and 10 late rows. Each case validates its results outside the timer, with one
warmup and ten single-call samples. At `overhead` the 1,000-element array
case stays below the 65,536-element parallel threshold.

## Native Array interfaces

The Python shards additionally collect sixteen native Array API cases per
scale from `benchmarks/test_native_array.py`. Eleven eager cases cover
arithmetic/selection, scalar and axis reductions, matrix operations and the
shared rolling/indicator kernels. Two ingestion cases exercise immutable
NumPy snapshots and read-only Arrow input. Separate cases measure ArrayExpr
collection, a static-weight Table/Array/Table bridge, and a four-entity owned
MACD stream. Its 640-row batches and 20,000-row cap are recorded explicitly.

These cases validate numerical values, dtypes, shapes and null masks against
independent finite-input references. They record a correctness preflight and
one warmup outside ten single-call samples. Oracle construction, validation
and identity hashing stay outside timers. Eager scopes include binding and
allocation costs. ArrayExpr and Table collection reuse a Runtime across
preflight, warmup and sampling. Cached templates may be reused. The v1
fingerprint retains `planning=fresh-per-call` for compatibility. The separate
`extra_info.planning_context` field records `shared-runtime-cache-eligible`.
The stream scope covers the full owned lifecycle through Arrow concatenation
and cleanup.
The native binary hash is evidence, separate from comparable dependencies.
Input hashes, shapes, parameters and thread settings enter workload identity.

The new Rust `native_array` target supplies five direct library microcases at
fixed small sizes. Constant/flat inputs have analytic output and null-warmup
oracles; the Python cases use bounded periodic prices. Both are discovered by
the existing suite, with unchanged schedules, shards and historical NumPy/JAX
timing contracts. Missing baseline-native cases are reported as new coverage.

Native benchmark controller tests run in `python-overhead` after locked
dependencies and the candidate wheel are installed. The P3 warm controller
guards run with pytest in `warm-10`; they are function-style tests and must not
be handed to unittest discovery. The preparation inventory also accounts for
the Rust release workflow's existing verifier tests. Neither check is waived
to make a failed preparation job pass.


The [Parquet row-group replay benchmark](../benchmarks/connectors/parquet_replay/README.md)
runs on a separate Linux runner on the same schedule. Two optimized workers
use the same source and saved cursor. The control reads through the prefix;
the candidate seeks to the saved row group and offset. Independent PyArrow
readback checks every ordered suffix row in each timed process. The job
retains paired observations and provenance without changing the consolidated
regression gate.

## Inputs, correctness and timing boundaries

Engine comparisons use identical Arrow input bytes within Python 3.13; the
isolated Python 3.9 Finance-Python worker reconstructs the same deterministic
values in pandas. All cases use deterministic entity and
timestamp ordering and up to 64 entities. Native generic stream cases use
1,000,000-row input batches; their preconstructed slices combine Arrow chunks
before timing. SQL, DataFusion, and Polars comparison fixtures retain their
historical 64,000-row Arrow chunks. Prices are
bounded exact eighths: `100 + sequence % 257 / 8 + sequence % entities / 8`.
This controls decimal accumulation drift in long rolling performance runs;
it is not a claim of numerical accuracy on arbitrary decimal sequences.
Decimal numerical regression fixtures are checked separately from the
performance workload.

SQL and raw DataFusion cover all fourteen native stream scenarios using the
same fixtures and independent oracles. Cumulative average partitions by symbol
and orders by event time and sequence. Argmax returns the row lag of the oldest
tied maximum in a partial or full 64/256-row frame; it uses DataFusion's
`array_agg`, `MAX` and `array_position`; the core registers the latter on its
DataFusion sessions. Unique count uses `COUNT(DISTINCT price)` over 64 rows. CS mean
partitions by exact event time. Window sum uses epoch-anchored, half-open
ten-second bins and preserves UTC microsecond timestamps.

Polars covers the same fourteen scenarios in both its 1T and 4T references.
Cumulative sum/count implements average; exact-time window means implement
CS mean; UTC timestamp truncation and grouped sums implement the epoch-anchored
ten-second bins. Unique count uses native integer-index rolling groups after
sorting by symbol, event time and sequence. Argmax uses per-symbol rolling
maxima and a forward ASOF lookup from each frame's starting row, keyed by
symbol and maximal price. The first matching row must lie in the frame;
subtracting its entity-local index from the current index preserves oldest
ties without expanding all frame members or relying on `arg_max` tie selection.
All computation stays inside
lazy collection; there are no Python per-row callbacks or precomputed answers.
The ASOF fixture has **zero tolerance**, on both engines. SQL therefore uses
a left equality join on symbol and event time, selecting the reference row
with the highest sequence on ties and retaining unmatched left rows. Its
`zero-tolerance-asof-equality-v1` identity describes this reduction; these
results do not measure a general nonzero-tolerance backward ASOF join.
All added SQL cases retain the original 10-to-10M scales, 64,000-row Arrow
chunks, 8,192-row execution batches and execute-to-Arrow timer. Calc Flow SQL
uses one or four target partitions; raw DataFusion uses 4. The existing
two-round, ten-sample collector measures Calc Flow SQL as new coverage when
the baseline catalog lacks their IDs.

`interval_join` uses exactly 64 keys and inclusive bounds of five seconds
before and after each left event. Both inputs contain the same Arrow rows and
project `sequence`, `right_sequence`, and the price product. The oracle checks
all pair identities and values, including boundary equality and duplicate-key
multiplicity. Native execution retains both sides and exercises watermark
eviction; an on-time out-of-order fixture covers arrival order separately.
SQL/DataFusion expand input across eleven literal integer-second offsets and
join the reference once, keeping one hash build within the runtime memory
budget. Polars uses eleven equivalent offset equality probes for this
one-tick-per-key grid. Their case identity records
`integer-second-offset-equality-v1`; these references do not measure arbitrary
non-grid interval SQL. Every interval backend has an explicit 1M-input-row
cap: the 10M fixture would emit roughly 110M rows. Its native timing scope is
`ready-enqueue-to-arrow/retained-interval-v2`.

Join, interval Join, ASOF, and projection also have native throughput cases
with 1,024-row input batches and exact-cursor event-log sources. Their scope is
`ready-enqueue-to-arrow/exact-cursor-batch-1024-v1`. Generic large-batch cases
use 1,000,000 rows. Named historical acceptance cases, including issue 406,
retain their declared 64,000-row batches and existing contracts.
Historical 1,024-row and 64,000-row fixtures also preserve existing Arrow
record-batch boundaries, including a small batch that crosses a 64,000-row
comparison-fixture chunk.
The interval cap applies to both batch sizes.
Its per-side row budget covers six input batches plus 768 history rows: the
peer may hold one batch in its Python queue, native prefetch slot, source fan-out,
bounded edge, and prepared ingress, while interleaved feeding enqueues this
side's next batch first.
The history allowance covers twelve inclusive 64-key ticks. Byte and per-batch
match limits remain 1 GiB and eleven times the input batch size. This budget is
independent of total input rows and applies unchanged after recovery.

Checkpoint/recovery variants run at 100k and 1M input rows with both batch
sizes. They use a declared 100 ms checkpoint interval and a distinct
`checkpoint-duration` workload. After a nonterminal input prefix reaches the
sink, feeding stops, a declared 100 ms delay runs, and the adapter awaits a
durable epoch acknowledgement. It cancels before additional input, restarts
the same graph and bindings from the managed manifest, and combines the
accepted prefix with the resumed suffix without deduplication. Ordinary sink
delivery remains at-least-once. Each source restores the exact next data
position from a stable cursor and legally replays its equal watermark.

The lifecycle scope
`ready-enqueue-checkpoint-100ms-ack-recover-to-arrow-v1` includes the delay,
checkpoint acknowledgement, cancellation, manifest reading, plan recompilation
and runner restart. Initial input construction, compilation and readiness
precede timing; final EOF/terminal checkpoint/cleanup and validation follow it.
The small-batch and checkpoint tables identify each backend and its configured
Tokio worker count. The checkpoint table reports the full lifecycle duration.
Raw evidence must attest batch rows, interval, source mode and binding IDs,
replay mode, workload, scope, an acknowledged nonterminal epoch and successful
recovery. Once all resumed sources are ready and before replaying any event,
the adapter records `resumed_last_completed_epoch`. Both the adapter and
the report validator require an integer at least as large as the latest
acknowledged nonterminal epoch. New variants remain `new-coverage` until a
matching baseline catalog declares the same dimensions and scope.
Independent NumPy/direct-window oracles check every measured output, all
payload columns, row counts, warm-up NaNs and finalization. Floating results
use `rtol=1e-10`, `atol=1e-10`, `equal_nan=True`. Both engine-matrix SMA forms
require a full 20-row slow window. Ten-row cases therefore have **zero finite SMA
outputs**: they measure invocation/warm-up cost, not valid-output throughput.

Warm cases retain the partial-window oracle and runner configuration.
`H0` in the result table is the initial historical preload, not a restored
snapshot before every sample. One untimed append warms the worker, so the
first timed cursor is `H0 + append_rows`; subsequent appends advance it.
Each raw sample records its exact `start_row`, checked against that sequence
on both sides. Warm cases retain the existing decimal input fixture.

| Scope                  | Included in measurement                                                                                                              | Excluded                                                    |
|------------------------|--------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------|
| Calc Flow SQL          | Compiled-plan execution, run session, registration, SQL execution after warm query-template reuse, output `to_pyarrow`               | Input construction, graph compilation, warm-up, validation  |
| Raw DataFusion         | Python `SessionContext`, table registration, SQL planning/collection, Arrow table                                                    | Input construction, query text, warm-up, validation         |
| Polars                 | Streaming-engine lazy-plan collection and Arrow output                                                                               | Arrow input conversion, lazy expression construction        |
| TA-Lib                 | Per-entity contiguous copies, SMA calls, composition, Arrow output                                                                   | Input construction and validation                           |
| Finance-Python         | Engine-matrix public operator `transform` over a prepared pandas frame plus copy/first-window masking, NumPy extraction, GC disabled | Frame construction, worker startup, warm-up, validation     |
| Ready native streaming | Input enqueue, sources/tasks/channels, rolling, watermarks, sink and combined Arrow output                                           | Plans, input events, runner startup/readiness, EOF/shutdown |
| Warm native streaming  | Preconstructed data enqueue, live source/task/channel, rolling/finalization, sink to Arrow                                           | Compilation, runner start, historical preload, validation   |

The scope table records what each column intends to measure. It is not a claim
that every column performs equal work. Calc Flow SQL executes one compiled plan,
and its untimed warm-up can populate the per-plan query-template cache, so
eligible immutable queries may skip SQL planning in later samples. Raw
DataFusion creates a new `SessionContext` and plans every sample. At small row
counts, fixed-mode Calc Flow runs can also use fewer effective partitions than
the requested `4T`; the heading names the requested configuration, not a
measured concurrency value.

Engine-matrix Calc Flow SQL and native-window cases compile with
`collect_diagnostics=False`, so plan text and physical metric traversal are not
part of either side of those comparisons. The dedicated SQL performance
benchmark and runtime diagnostics still exercise them.

The engineering engine matrix and the report-operator Finance-Python table are
separate scopes. Engine-matrix samples include the prepared-frame copy, first
window masking, and disabled GC described above. The report-operator table times
only the public `transform` call and leaves GC enabled. Do not compare those two
Finance-Python columns directly. The engine matrix's native-stream `filter`
scenario selects rows where `sequence % 4 = 0`. Each wheel uses symbolic
modulo when available and an equivalent SQL predicate otherwise. The two
wheels can therefore exercise different execution paths. Python pytest
benchmark shards use their test assertions as their correctness gate.
The stream-operator and DataFusion shards validate
output schema, full values, and null masks against independent oracles (with
order-insensitive comparison where SQL does not define row order); other
shards may still use lighter representative checks. The engine matrix has
separate full-value oracles.

The shared hash-locked benchmark environment uses Polars 2.2.0 and the published
DataFusion Python 55.0.0 package. Rust uses DataFusion 56.0.0 with Arrow 60.2.
The paired SQL report reads versions from the compiled crates and compares
Calc Flow SQL with direct DataFusion native `ASOF JOIN` on sparse timestamps.
The Python engine matrix keeps its zero-tolerance equality reference in
DataFusion Python 55. Recreate the benchmark environment from
`benchmarks/requirements.lock` after this upgrade.

Polars lazy collection explicitly requests `engine="streaming"` and records
`polars_engine` alongside its installed package version and actual thread pool.
Polars 2 changed the lazy `auto` default, so the comparison does not depend on
that default or process engine affinity. Materialized Arrow output remains
inside the timer; key-based sorting and oracle validation remain outside it.
Group and join row order is not assumed.

The `polars_engine` setting is required and checked for both Polars references.
It does not participate in Python suite or Calc Flow worker environment
comparisons, so release workers that predate this metadata remain comparable.
Package versions, machine/thread identities, and native hashes are still checked.

Calc Flow SQL runs with one or four target partitions and Tokio workers,
reported as `Calc Flow SQL (1T)` and `Calc Flow SQL (4T)`. Raw DataFusion
uses 4. Native streaming reports one or four Tokio workers as
`Native stream (ready, 1T)` and `Native stream (ready, 4T)`. Polars references
run in separate fresh processes with `POLARS_MAX_THREADS=4` or `1`, reported as
`Polars (4T)` and `Polars (1T)`. Measurement and artifact validation check the
actual thread configuration against each case. All other multi-thread engine,
warm and diagnostic workers also use 4T; only explicit single-thread references
use 1T. BLAS helper pools use one thread. The Python benchmark fixtures retain
their own query configuration and timing boundaries. Cross-library native
streaming uses an already-started runner with **empty rolling state**. Each
invocation compiles a fresh single-use plan, awaits runner startup and the
source's first poll through the startup data gate, then starts the timer before
enqueueing preconstructed data and watermarks. It stops after every expected
row reaches the sink and the Arrow tables are combined. EOF, job completion
checks and cancellation/cleanup happen afterward, outside timing; unexpected
extra output during completion still fails the sample. No dummy data or history
is preloaded for ordinary stream cases. Static Join preloads its dimension and
waits for the Join's accepted right watermark before timing; the timed interval
starts with the first quote enqueue. The left-state assertion happens after
timing. Persistent warm append remains a separate workload.

Cross-library columns are application-boundary references, not interchangeable
kernel measurements. The native columns are labeled `Native stream (ready, 1T)`
and `Native stream (ready, 4T)`.
Report contract v3 validates the ready-runner timing scope and complete
sample statistics. Both revisions must be measured with the same scope;
do not subtract a separately measured startup time from another report.
The current native stream scope is
`ready-enqueue-to-arrow/bounded-feeds-v7`: input slices combine their Arrow
chunks before timing and use the 1,000,000-row stream default. The updated
generic and interval scopes keep historical 64,000-row results separate.
ASOF lockstep waits use
sink delivery events, with no `job.status()` polling in the timed ASOF path.
Delivery of all accepted left rows proves finality for this workload, but
does not wait for the operator's subsequent status update. Static Join polls
right-side progress only during dimension setup, outside timing. Its post-timing
status assertion rejects any quote retention or eviction. The native static
Join boundary excludes dimension admission; reference-library measurements
retain their own documented preparation boundaries. Removing this setup cost
is a scope change, not evidence of a Join kernel speedup.
A baseline declaring a different stream scope makes native stream cases
`new-coverage`; SQL and warm-append comparisons retain their existing gates.
No performance improvement is inferred across the scope change.
These settings describe target/pool sizes, not measured CPU utilization;
TA-Lib calls remain sequential per-series operations.

## Report operator comparisons

The scheduled `report-operators-64000` shard covers all 61 individual operator
expressions at 64,000 rows. It has 180 measured cells across native compiled
Batch, native ready Streaming and the isolated Finance-Python 0.9.10 worker.
The consolidated Markdown and raw shard artifacts include the full inventory.
For paired native revisions, baseline admission checks the declared operator,
workload contract, dimensions and backend timing scope. A confirmed absent or
different declaration makes the case candidate-only. An unreadable or
incomplete baseline catalog keeps the paired gate in force. Use
`scripts.benchmark_suite run` or the `suite-recovery` workflow to run this shard
from release wheels.

The [standalone collector](../benchmarks/report_operator_comparison.py) shares
the operators, validation and engine adapters. It also supports the two larger
workloads from the Alpha-Mind report for local comparisons.

| Workload      | Rows        | Entities | Ticks per stream chunk | Cases                     |
|---------------|------------:|---------:|-----------------------:|--------------------------:|
| `64k`         | 64,000      | 64       | 100                    | 61                        |
| `762k`        | 762,048     | 64       | 100                    | 61                        |
| `3000-stocks` | 762,000     | 3,000    | 10                     | 12 cross-section cases    |

Each full operator set has 26 time-series, 12 cross-section and 23 row-local
or arithmetic cases. The stream source sends explicit watermarks after each
complete timestamp chunk and finalizes the last group before timing ends.
Every engine is checked against an independent NumPy or scalar oracle in
sequence order. The native validator checks the UInt64 sequence and the operator’s
Arrow value type before numerical normalization. The oracles cover partial
rolling windows and missing values where the case uses them. Scheduled
collection and artifact validation require the prepared row count on every
sample and verify the Finance-Python worker identity. Finance-Python has 58
supported cases in the full set. `rsi20`, `cs_demean` and `cs_winsorize` have no
matching reference in this comparison. The native winsorization case uses
Type 7 linear quantiles at 5% and 95%, independently checked with NumPy.

`cs_percentile` rescales Finance ranks to the same endpoint convention.
The generator uses deterministic synthetic inputs with the report's workload
sizes. Use the JSON from a single run for its cross-engine ratios.

Batch timing covers compiled native expression execution and Arrow output.
Streaming timing covers ready-runner enqueue through combined Arrow output.
Finance timing covers only the public transform over a prepared pandas frame.
Construction, warm-up, validation and stream shutdown are outside the timers.
The standalone collector rotates engine order and records raw samples and
medians. The scheduled collector uses two rounds of ten samples per backend
cell and publishes candidate medians across engines.
Treat these observations as descriptive cross-engine measurements under the
selected workload and timing scopes. Revision regression decisions use the
[paired protocol](#revision-comparisons-and-regression-gate).

Run from the repository root using an installed Calc Flow package and the
benchmark dependencies. Set `FINANCE_PYTHON_PYTHON` to the pinned interpreter
prepared in [the benchmark setup](../benchmarks/README.md#rolling-indicator-implementation-comparison).
Repeat `--case` to select individual operators, and add `--validate-only` to
check the selected workload without retaining timing samples. Omitting the
Finance interpreter runs Batch and Streaming only. Pass the `release.json`
produced by `python -m scripts.benchmark_suite build` to `--build` to verify
the wheel beside the manifest and the installed native module before execution.

```bash
FINANCE_PYTHON_PYTHON=target/finance-python-venv/bin/python \
  python -m benchmarks.report_operator_comparison \
  --workload 3000-stocks --case cs_mean --case cs_rank \
  --output target/report-operator-comparison.json
```

## Revision comparisons and regression gate

The results table shows median process peak RSS in MiB for each revision.
For interleaved comparisons, the **Process peak RSS trend** column compares
the candidate and baseline medians separately in each round. Growth above
5% in both rounds is labeled `repeated growth`, in one round `mixed`, and
otherwise `within threshold`. Each side must have one valid positive byte
count per timed sample in both rounds. The report marks gaps as
`incomplete RSS` and other comparison types as `unpaired`.

A worker's lifetime high-water mark includes preparation and earlier samples.
Read repeated growth as a reason to investigate the case. Timing verdicts
and the separate cross-section execution RSS checks keep their own rules.

The benchmark workflow resolves immutable base/head commits before building
clean release wheels. An explicit full baseline SHA — the manual dispatch
input or a pull request's base — always wins. Without one, scheduled runs
anchor at the newest `calc-flow-python-v*` release tag reachable from the
head, so a regression keeps failing the gate until it is fixed or a release
is deliberately cut; the first parent is used only when no release tag is
reachable or the release commit is the head itself. Manual dispatch runs keep
the first-parent default. To reproduce the scheduled comparison on demand,
select `scheduled_baseline` or run
`gh workflow run benchmark-suite.yml --ref main -f scheduled_baseline=true`.
There is no silent fallback to a different successful run or debug wheel.

The Rust and cross-section order shards use the first parent on scheduled
runs and honor an explicit baseline SHA. The Rust harness compiles the
candidate bench file against the baseline source with current
`benchmark-internals` APIs. Its `rust-baseline` build has a separate cache key
and sealed artifacts, which the cross-section order shard reuses. The other
shards use the resolved default baseline wheel.

The complete report header records the resolved provenance as
`Baseline: release <tag> (<sha>)`, `Baseline: first parent (<sha>)`, or
`Baseline: explicit (<sha>)`. When the first-parent baseline differs,
the header adds `Rust and cross-section order baseline: <description>`.
Invalid or missing provenance displays `unresolved` in the corresponding
line and fails the gate.

For every Calc Flow engine/warm case:

1. Install both sealed wheels into separate import directories on one runner.
2. Engine workers use the common candidate harness for both sealed wheels;
   warm workers load adapters from the source checkout matching their wheel.
   Verify loaded native hashes, dependencies, machine/thread identities and
   workload dimensions; warm up outside timing.
3. Collect ten pairs in alternating AB/BA order. Warm workers advance through
   exactly the same input cursors. No forced GC is included in the interval.
4. Repeat with a fresh worker pair. Retain every original pair; estimate each
   round's median of `100 * (candidate_i / baseline_i - 1)` and its interval.
   Show combined P50/P95, throughput and round minimum ratios separately.

For each round, use a conservative exact 95% median confidence interval from
binomial order statistics, without interpolation or bootstrap randomness.
With ten pairs its bounds are the second and ninth sorted changes, giving
97.85% coverage under independent pairs with a common change distribution.
This construction follows [NIST TN 2119, section 5.3](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf).
Alternating AB/BA mitigates drift but does not prove independence or remove
hosted-runner autocorrelation. Coverage is per round, not simultaneous over
the complete matrix; a median interval does not bound tail latency.

The gate fails only when **both** round confidence lower bounds exceed +5%.
If any upper bound exceeds +5% without both lower bounds exceeding it, the
result is `inconclusive`. Both upper bounds below -5% indicate `improved`;
otherwise the result is `no-confirmed-regression`, not proof of equivalence.
Minimum ratios remain diagnostic: comparing unrelated best samples can signal
a slowdown even with identical binaries and nearly unchanged P50 values.
The fixed +5% threshold, two-round sample budget and correctness checks remain
unchanged; the suite does not retry measurements to select a passing timing result.
External libraries are measured references, never fake historical baselines.
The pytest/Criterion suites run ABBA whole-suite
blocks. Their deltas remain informational because those blocks are not
per-call paired observations. Allocation counters have a separate unit-correct
table and are not mislabeled as milliseconds.

Cases the baseline catalog never declared — a newly added engine/warm case or
suite-block benchmark — are measured on the candidate build alone and
reported with the `new-coverage` verdict instead of the paired gate; cases
the baseline declared keep the full interleaved gate. The suite resolves
case IDs from declarative assignments, including aliases of previously
resolved constants, without executing the baseline catalog. Historical
defaults apply only to absent declarations. An unreadable declaration of a
case dimension keeps the full paired gate in force. With the
scheduled release anchor, cases added since that release therefore carry no
paired verdict on scheduled runs until the next release's baseline catalog
declares them.

Python suite blocks execute each checkout's own benchmark tests with the
current harness's collector and shared `benchmarks/support.py`, including
when the baseline checkout has an older recorder. Reports retain benchmark
source and shared-support hashes; the support also contributes to the harness
hash. Ordinary Python cases record raw machine, dependency, and workload
identities with SHA-256 fingerprints. Workload identity includes scenario,
timing scope, backend, scale, dimensions, row counts, and seed; array cases
retain their more specific contract-v2 identities.

The two Python rolling-kernel cases (`sma20` and `dual_sma`) accept one
reviewed source change from the November 14 release. Commit `83088c5d`
removed `profile=stable_v1` from an untimed plan-explanation assertion.
The direct-window oracle, paired plans, inputs and timed code are identical.
Each block also records its checkout's `benchmarks/symbolic_support.py` hash.
The comparison requires the reviewed helper, valid raw identities and a
matching shared-support digest in all four blocks. The report retains the
two pinned source hashes in release-to-main order under `rolling_explain_source_sha256`.
All other fingerprint, support, dimension and sample checks still apply.

The December 13 release comparison covers untimed value checks for array,
DataFusion, fan-out, stream operator and symbolic benchmarks. The lifecycle
case shares the symbolic test file. `scripts/benchmark_suite/pytest_sources.py`
lists the exact nodes and ordered source and helper hashes. All four blocks
must match. The report retains both sides under `oracle_source_sha256` and
`oracle_<module>_sha256`. A null baseline for `datafusion_oracles` records
the file's verified absence from that checkout.

After the December 17 release, commit `32d3d90f` added a `cs_winsorize` branch
to `report_operator_oracles.py`. None of the nine stream operator scenarios
calls it. Only those Python nodes at the four reviewed scales accept this
ordered helper change. All four blocks must match the same pinned test file,
`warm_stream.py` and `rolling_indicator_comparison.py`. The report retains
both helper hashes under `oracle_report_operator_oracles_sha256`.

Commit `8d1fc7ab` made the DataFusion result checks explicit so they also
run under optimized Python. All ten DataFusion cases at each of the four
scales still time only `plan.execute`. For the December 17 release comparison,
all four blocks must match the pinned `test_datafusion.py` and the ordered
`datafusion_oracles.py` hashes. The report records both helper hashes under
`oracle_datafusion_oracles_sha256`. Any additional helper change invalidates
the comparison.

For an older baseline, a reviewed node can receive `new-coverage` only if
the sealed Git tree lacks its test file. Both baseline blocks must be
populated, and both candidate blocks must agree on identity and match the
reviewed candidate sources. Missing observations alone cannot establish
that a benchmark is new.

The shared recorder checks stream operator row counts before fingerprinting
them. Both joins read two inputs, window aggregation emits one row per
`window_ticks` input rows, and the other scenarios preserve row counts.
The workload retains `rows_per_input` alongside both totals.

The Rust suite retains the full `Cargo.lock` hash and aggregate compiled
dependency identity for provenance. Each case's comparison fingerprint covers
only its own benchmark target's compiled packages, enabled features, target
kinds, profiles, and Rust/Cargo versions. Registry packages retain lockfile
checksums. Local patches declared under `[patch.crates-io]` in `vendor/` retain
their relative source paths and SHA-256 fingerprints of all file paths and
contents, with package names and versions checked against the manifest and
lockfile. Identical vendor sources compare across checkout and temporary harness
locations; changing patch contents invalidates the comparison even when the
package version stays the same.
Adding a target does not invalidate comparisons for unchanged shared targets.
The inventory comes from Cargo's
[compiler-artifact messages](https://doc.rust-lang.org/cargo/reference/external-tools.html#artifact-messages),
including cache hits. Unused optional connector dependencies can change without
invalidating a core-only comparison. Changes to compiled dependencies fail
closed unless an exact release comparison is declared as described below;
incomplete build logs or unsupported dependency sources still fail closed.
The core package's source revision remains bound to the release identity.

`benchmarks/rust-dependency-migrations.json` declares directional, per-target
release comparisons across real dependencies. Each endpoint pins the original
lock hash, original scoped workload fingerprint and actual compiled dependency
fingerprint, including package/checksum/features/profile and compiler identity.
The declaration also pins one common measured workload fingerprint, a reason
and an evidence reference. Unknown changes remain incomparable. Applying a
declaration adds `dependency_migration` to all four blocks and lists it in the
shard's `dependency_migrations`; it never replaces either dependency fingerprint
or edits source, locks or compiled graphs. Collection and aggregation recompute
the attestation from provenance, and block comparison checks its target,
direction and common workload. Markdown labels these rows **cross-dependency
release**. Their statistics, allocation checks and coverage gates are unchanged;
legacy suite-block verdicts remain informational, and the interleaved +5% rule
is unchanged.

The `stream_join_perf` handler preflight checks every column of the 10,000
one-to-one pairs and 100,000 fan-out pairs in ingress order. The fan-out
fixture has identical values within each key. The recovery check adds a
distinct key, timestamp and amount on each side before capture, restores the
snapshot and probes both keys from the opposite side. The right-input handler
timers cover that input's `process_data` call. Preflight runs outside those
timers and supports the current native join snapshot layout 12. On the
original AC19 platform and workload, candidates must sustain the frozen
throughput floors of 1.12M rows/s for no match, 491k for one-to-one, 75.0k
for fanout10 and 135k for eviction. Each floor is 80% of the original lower
95% bound. Report timings by platform and verify slopes and ratios across
runs.

The shared Criterion inventory contains the four handlers and
`checkpoint/capture_dirty_20k`, which times the first capture of 20,000
dirty rows.

For the native writer, `--native-component join_capture_restore_1m`
records preparation, capture and restore separately. `join_compaction_1m`
checks stable pages and continued results after recovery. Both require
`benchmark-internals` and have independent workload identities. Release
comparisons compile the same shared Criterion inventory against each product
revision and retain both original harness digests.

### Join/ASOF acceptance measurement controls (#428)

The maintained `join_asof_acceptance` / `issue406_*` collectors retain the
original eight targets and raw observations. Processing, snapshot, restore,
preparation, handler and combined phases now carry process CPU and individual
Linux task scheduler runtimes. Runtime processing excludes dimension preload;
the instrumented ASOF cut additionally records CPU through the completed output
frontier, before trace serialization. Event inventories retain each data
message's RecordBatch row counts without coalescing inputs.

Serial samples exceeding process CPU = 2× their target phase wall time are
invalid. Parallel cases require explicit `cpu_budgets[case_id]` in the frozen
collection plan, at most the assigned CPU count. Python uses `process_time_ns`;
new native components use the safe `nix` wrapper for Linux
`CLOCK_PROCESS_CPUTIME_ID`, reporting its actual `clock_getres` resolution in
`calc-flow.phase-resources.v2`. This includes all process threads, including
workers that exit before the final snapshot. Unavailable, backward or malformed
process clocks and missing/zero resolution cannot produce measured evidence.
Non-Linux native measurements remain unavailable. The optional, Linux-only
`nix = 0.27.1` dependency is activated only by `benchmark-internals`.
Both retain per-thread `schedstat` runtime and TID/start-time identity. Exited
threads' CPU remains in the process total, with departed identities explicit.
Thread endpoint snapshots bracket the process interval and are attribution
diagnostics, not a replacement process clock. A native interval whose CPU plus
two resolution ticks cannot establish its budget remains inconclusive, including
zero-tick short callbacks. Missing CPU evidence cannot complete acceptance.

The closed overlay adds only the existing pinned nix package to calc-flow's
lock dependency list, seals the exact effective lock bytes, and retains the
original product lock fingerprint. No package version or checksum is replaced.
Both revisions use the same benchmark dependency. The collector verifies each
artifact's build provenance and the bytes installed for execution.

The native check-only `join_layout_controls` component executes production Join
and ASOF callbacks for single-record, sliced multi-record `[7, 9, 8]`, recurring
keys with decreasing timestamps, and 1024-byte Utf8 keys. It validates every
output tuple, input immutability and owned cleanup. It records callback/row,
RecordBatch, key-byte, distinct-key and timestamp-descent counts. Candidate Join
preflight seals these controls with the product SHA and binary digest once per
collection. They establish coverage, not performance samples. Run the focused
regressions without collecting the eight-target matrix:

```bash
cargo test --locked -p calc-flow --features benchmark-internals \
  --test native_join_components --test native_matched_fixture
python -m unittest scripts.test_issue406_measurement scripts.test_issue406_report
```

The compaction component polls actual preparation once, then marks its prepared
incoming batch ready. It records readiness, preparation completion and handler
start/end on one monotonic timeline. Native Join preparation has no legacy
base/delta worker compaction; handler dispatch remains serialized by the
operator borrow. `queue_seconds` measures benchmark readiness to dispatch, not a
production edge queue. Preparation, handler, queue and combined p50/p95/p99 stay
separate; queue time overlaps preparation and must not be added again. The
witness checks that left-only appends preserve every right native page and that
restore replays identical output. This stable-page check is not a dirty-page
copy-on-write cost measurement and establishes no handler-overlap claim.

Rust workload fingerprints are scoped per bench target: each case's
`workload_fingerprint` covers only its own `crates/calc-flow/benches/<target>.rs`
bytes, so editing one bench source removes timing classification from that
target's cases alone. A bench source change that only affects the harness
pipeline has one explicit, auditable path to a green comparison: declare it in
`benchmarks/rust-workload-migrations.json`
with the target name, the exact baseline and candidate source SHA-256 values,
a reason, and a reviewing reference. A declaration applies only when both
sides' observed source bytes match it exactly; the accepted cases then carry a
`workload_migration` marker naming the reference, both revisions' provenance
documents keep their real differing workload identities, and the applied
migrations are listed in the shard's JSON artifact. Undeclared or mismatched
workload changes still fail closed, now scoped to the changed target.
A declaration also retires cases its candidate source removed: when the
candidate measured that target, a case only the baseline blocks still report
is dropped instead of failing as a missing block. Without a declaration, a
removed case still fails.
The Join and SQL/DataFusion targets each compile a common harness against
both product revisions. Each requires its own exact migration declaration
when the baseline benchmark source differs. Join retains its five cases.
The seven SQL cases use the same queries on both sides. The arithmetic
projection and the `price > 105.0` filter alias the input table to keep both
engines on matching DataFusion plans. Their self-tests check plan hashes
and output partition row counts at one and four partitions.
The SQL binary reads its product's lock at build time so the dependency
fingerprint survives cleanup of the temporary build directory.
Two pinned DataFusion 55 baselines retain their six-case SQL harness after
the exact migration check. They predate native ASOF JOIN, so the seventh
case remains new coverage against those baselines.

### Join/ASOF acquisition protocol

`calc-flow.issue406-milestone.v2` in `scripts/benchmark_suite/issue406_milestone.py`
uses 1T and 4T configurations and pairs a sealed baseline and candidate.
Both products require enabled and OFF builds of
`stream_join_perf` and `stream_asof_e2e`, plus ordinary and traced wheels with
the required source, compiler, dependency, installed-member and artifact audits.
By default the build, execution and harness SHA fields identify one clean tool
commit.

The current milestone can explicitly opt into source policy
`calc-flow.issue406-build-execution.v1`. This separates original build provenance
from a newer execution/fixture tool without changing either product identity:

- `harness_git_sha` and `execution_git_sha` identify the real clean execution
  checkout; `build_harness_git_sha` remains the original receipt's build tool.
- `build_harness_source` is an absolute path to an independent, clean Git
  checkout of that original build tool. A source export without Git identity is
  insufficient. Restore the sealed build commit/bundle without editing receipts.
- `sealed_files` includes every Python tool under `benchmarks/` and
  `scripts/benchmark_suite/`, plus `scripts/toolkit.py`, in **both** checkouts.
  Untracked Python/fixture tools and missing or wrong seals are rejected.
- `build_execution_diff` contains `path` and `sha256` for the canonical binary
  Git patch returned by `issue406_sources.source_diff(execution_root, build_sha,
  execution_sha)`. Write that string unchanged and seal the file. The validator
  independently compares it with the actual commits. The original build commit
  must also be available in the execution checkout's Git object database.
- The `crates` and `python` trees, Cargo/lock/project manifests, Cargo/toolchain
  configuration and original overlay/provenance recipe files must have identical
  Git objects across build and execution. Original fresh attestations are checked
  using the independent build checkout. All ordinary/traced/native product,
  toolchain, codegen, dependency/profile, byte, installation and pair checks stay.
- `preparation_main_git_sha` records the exact main checked before preparation.
  Its compiled inputs and entire benchmark fixture tree must match execution.
  This includes the interval cap `6 * batch_rows + 768`, with unchanged byte/match
  limits. Both B/C fixtures use that same sealed execution configuration and full
  identity/value/schema oracle.

Unknown source policies fail closed. With no source-policy override, the tool
SHA is shared. Seal the exact baseline, candidate and tool identities before
acquisition. Ordinary wheels record the build tool's `harness_git_sha`, and the
collector verifies artifact and installed-binary hashes. An OFF sample requires
successful cleanup and evidence that checkpoints stayed disabled.

The inventory contains the original 38 semantic cases plus ASOF 10M per side
on one CPU in three checkpoint modes and interval Join 1M per side on one/four
CPUs in three modes. The interval path reuses the maintained workload and graph,
seals both Arrow inputs, project, submission order and full output oracle, and
checks both sequence identities, multiplicities, types and values. Its processing
clock submits interleaved events without the ASOF one-output-per-input barrier.
New workload observations use the same process/per-thread CPU, resource guard,
release provenance and lifecycle validation as the original runtime cases.

The fixed counts are **47 semantic cases / 45 physical groups / 94 semantic
arms / 90 physical arms**. Row 4's capture/restore metrics and row 5's two handler
metrics each share a physical observation. Two rounds of ten adjacent AB/BA
pairs, with one discarded warmup per arm per round, yield **1,800 measured calls
and 180 warmups, or 1,980 physical calls**. These are not process-start counts;
fixture preparation, correctness controls and preflight operations are additional
work inside the same total budget.

Builds are separate. Before any collection preparation, set
`execution_sha` to the clean execution commit and `observed_main_sha` to the
verified remote `main` commit. Create a new accounting anchor, then prepare and
seal the plan and its artifact inventory. Set `plan_sha256` to the sealed
plan's SHA-256 before starting collection.

```bash
python -m scripts.benchmark_suite.issue406_run \
  --begin-preparation target/issue443/preparation.json \
  --expected-execution-sha "${execution_sha:?set the clean execution commit}" \
  --expected-main-sha "${observed_main_sha:?set the verified remote main commit}"
# Prepare and review plan.json using the milestone ENVELOPE, inventory(),
# cpu_budgets(), exact B/C release descriptors and sealed_files.
python -m scripts.benchmark_suite.issue406_run \
  target/issue443/plan.json target/issue443/results \
  --plan-sha256 "${plan_sha256:?set the sealed plan SHA-256}"
```

The plan's `preparation_anchor` contains the anchor's path and SHA-256, also in
`sealed_files`. The controller requires the same kernel boot and monotonic clock,
and charges all elapsed time since that anchor: plan/fixture preparation,
preflight, startup, oracle, warmup, collection, cleanup, analysis and sealing.
It records actual `preparation_elapsed_seconds`; `precharged_seconds`, including
an asserted zero, is forbidden. Creating an anchor cannot overwrite an old one
or execute a collection. Never reset an anchor to recover spent collection time.
The guarded CLI checks the clean execution checkout, remote main and matching
compiled/fixture inputs before creating the exclusive anchor file. A failed
guard creates no anchor. The explicit source policy requires the anchor's
`source_guard` to match execution and `preparation_main_git_sha`; old unguarded
or failed-run anchors cannot be reused. Summary JSON and text retain distinct
build/execution identities, including after an early stop.

The envelope is 5,400 seconds total, with collection cutoff at 4,800, settlement
deadline at 5,100, a 300-second settlement reserve and five-second startup/seal
allowances. Row 5 retains cumulative 360-second arm / 720-second group limits.
Serial CPU is limited to 2× target wall time; every four-CPU case explicitly
declares 4×. Owned RSS must stay at most 24 GiB, available memory at least 4 GiB,
output at most 20 GiB and free disk at least 10 GiB. Missing sources, inventory,
CPU evidence, ownership cleanup or exhausted resources/budget stops acquisition.
There is no retry, sample expansion, third product or automatic budget extension.

Reports retain all eight formal conditions and separately list the tighter
planning targets, including ASOF10M, interval1M and runtime 0.1 ms per actual
input data batch. LOW and ON limits are the corresponding absolute OFF goal
divided by 0.90 and 0.75, respectively. For example, Join1M single-CPU LOW/ON
limits are 66.67/80 ms even when measured OFF takes 200 ms. ON also requires
completed, advancing nonterminal epochs; a fast finite run without them remains
unmeasured for periodic impact. The runtime floor divides each projection sample
by its recorded input data-event count, checked against RecordBatch geometry.

The paired revision gate remains two rounds with ten AB/BA pairs and the
maintained median confidence intervals; cross-mode, cross-size and component
medians are not temporal pairs. The post-compaction, preparation, queue and
combined clocks describe the resulting phases without measuring overlap.

## Standalone paired measurements

The optional `python -m scripts.release_performance` command measures ordinary
Python cases and the Rust `core` and `stream_join_perf` targets outside the
Python package release workflow. It builds and installs sealed
baseline/candidate wheels separately and records the loaded
Python native hash and each Rust benchmark binary hash. The formal baseline
and candidate commits must differ; `scripts/release_baseline.py` selects the
baseline for a manual comparison.

The standalone Python collector runs the current candidate's benchmark
declarations against both sealed native builds at `overhead` scale. Rust runs each
revision's compiled cases with the compiled-dependency and target-scoped
workload identities described above. Both sides must have matching, nonempty,
duplicate-free inventories; this collector has no `new-coverage` exemption.

The `core` Criterion target uses `cargo rustc --profile bench` with 64-byte
loop alignment applied only to the bench target. This keeps its sub-nanosecond
plan getter check from changing when a version-only binary layout shift places
the loop across an instruction-cache line. The product library retains the
ordinary bench profile, and the other Rust targets keep their existing build
command. The baseline and candidate use the same alignment setting.
The `execute/sql_sum_range_single_expiry_1024_rows` case exercises the real SQL
RANGE rewrite with one expiration per step and nullable values; its warm-up
checks the complete output and native rewrite admission before timing.

Each case receives two rounds of ten adjacent baseline/candidate invocation
pairs, alternating AB/BA. Every invocation starts a fresh isolated process.
Its observation is the median of its saved pytest or Criterion raw samples,
using the fixture's existing timing boundary. Process startup, builds,
warm-up, and correctness checks stay outside that boundary; JAX completion
remains inside its timed calls. Separate summary means or whole-suite ABBA
blocks cannot substitute for these invocation pairs.

All observations must match the expected sealed native/binary hash and have
compatible machine, dependency, and workload identities. Raw identity objects
must reproduce their fingerprints. Missing pairs, reused worker identities,
incorrect execution order, invalid samples, or failed correctness checks are
evidence errors and invalidate the comparison.

The collector applies the same two-round paired-median interval and +5%
verdict rules as the engine/warm gate. A timing-only `inconclusive` result does
not itself fail this gate, but is not proof of equivalence or improvement.
Invalid or incomparable evidence fails regardless of timing. The separate
stream lifecycle quantile, rolling-kernel, and allocation gates still apply.
`--allow-dependency-drift` records acknowledgement only; it does not permit
classification across incompatible dependencies or waive identity checks.
`scripts/verify_perf_gates.py` rejects independent pytest/Criterion summaries
as paired evidence.

## Reports and failure behavior

The final always-run job publishes all result rows, with dimensions, timing
scope, base/head P50, P95, rows/s, percentage change, diagnostic round minima,
paired round medians with confidence bounds, and verdict.
A second table places every supported engine implementation side by side. No top-N
filtering is applied. Build, measurement and summary artifacts retain raw
JSON/JSONL samples, original runner formats, stdout/stderr, release/native and
harness hashes, exact source refs and environment identities for 30 days.

Each Rust build archives its available JSON, JSONL and log files for 30 days
under `benchmark-rust-evidence-<side>-<run>-<attempt>`, even if a compile
failure skips measurement. The one-day transfer artifact carries the binaries.
The summary reads only `benchmark-suite-*` results, so build evidence cannot
stand in for a missing Rust measurement.

The Markdown report lists confirmed performance regressions and evidence errors
under separate headings. In the consolidated `summary.json`, `regressions`
contains the case IDs that exceeded the paired gate and `evidence_errors`
contains validation or collection failures. The existing `errors` field
includes all blocking reasons. Either category produces a failing exit status.

Engine/warm worker requests retain separate `request-*.started.json` and
completed/failed records, including side, zero-based round/sample, phase and
the original release manifest. Warmup uses `sample: null`. Each validated
sample also updates its round's `partial.json`; an error row includes this
`partial_evidence` without treating an incomplete round as a comparison.
Worker-local traces flush lifecycle milestones after timing or on failure.
Recovery milestones distinguish prefix checkpoint/cancel, restore/readiness,
collected rows, queued EOF and waiting for the terminal outcome.

Before cancelling owned completion tasks, stream failures write
`failure-before-cancel.json`: job status, source positions/cursors/queue state,
sink rows and bounded checkpoint manifest evidence. A push attempt is distinct
from confirmed EOF enqueue or consumption. The completion wait remains 600
seconds and IPC wait 900 seconds; no retries or fallback passes are added.
If IPC itself cannot respond, the parent retains the request, process identity
and available checkpoint files; in-process state may be unavailable.
Diagnostic failures and worker-close errors are retained as notes without
replacing the primary error. Native lifecycle stalls remain unresolved unless
a reproduction establishes their cause; adding diagnostics is not a runtime
fix or a release-gate pass.

Wrong/dirty releases, incompatible workload fingerprints, missing or duplicate
cases/shards, changed confirmation environments, failed correctness and
nonfinite observations all fail closed. Missing known catalog cases appear as
error rows. If a suite runner fails before discovery, its unavailable inventory
is explicitly shown rather than invented. The complete Markdown/JSON remains
an artifact if it exceeds GitHub's step-summary size limit; overflow fails
instead of silently truncating rows.

The standalone collector writes `results.json` and `summary.md` for each suite.
Its merge command checks sealed release manifests, Rust build provenance,
inventories, and raw pairs, then writes the combined verdict. Each
Rust build records its binary SHA-256 in `binary-sha256.json`; suite reports
retain the same digest so the merge can check every case seal against its
build. Each case retains `pairs.json`,
per-invocation `observation.json`,
raw pytest/Criterion data, and a `failure.json` when an invocation fails.
Command records beside logs include arguments, working directory, thread
settings, exit code, and errors. Build records, dependency provenance, and
harness hashes remain available with collected samples when a later step
fails. The Python publishing workflow does not run this collector.

## Local reproduction

Use clean candidate and baseline checkouts. Run the current candidate harness
for both releases; it supplies the same workload to both engine revisions.
Generated files stay under `target/`, not in `python/calc_flow/`.
Before an engine shard, prepare the pinned Finance-Python 3.9 environment using
the commands in [benchmarks/README.md](../benchmarks/README.md).

```bash
UV_CACHE_DIR=target/uv-cache uv venv target/benchmark-venv
UV_CACHE_DIR=target/uv-cache uv pip sync \
  --python target/benchmark-venv/bin/python \
  --require-hashes benchmarks/requirements.lock
git worktree add --detach target/base HEAD^
target/benchmark-venv/bin/python -m scripts.benchmark_suite build \
  --source target/base --output target/releases/baseline
target/benchmark-venv/bin/python -m scripts.benchmark_suite build \
  --source . --output target/releases/candidate
FINANCE_PYTHON_PYTHON=target/finance-python-venv/bin/python \
  target/benchmark-venv/bin/python -m scripts.benchmark_suite run \
  --shard engines-1000 \
  --baseline target/releases/baseline/release.json \
  --candidate target/releases/candidate/release.json \
  --baseline-source target/base --output target/results/engines-1000
```

The example pairs against the head's first parent, which matches manual
dispatch defaults and the baseline for the Rust and cross-section order
shards. To run the cross-section order comparison locally, use
`--shard cross-section-order` and omit the Finance-Python environment
setting. Scheduled runs and dispatches with `scheduled_baseline=true` pair
their engine/warm shards against the newest reachable `calc-flow-python-v*`
release tag, so check that tag out as `target/base` to reproduce them.

Run every emitted catalog shard to reproduce the complete benchmark gate. A single
shard's own `summary.md` is useful locally; the complete summarizer deliberately
fails when shards are missing. To update dependencies, regenerate and commit
`benchmarks/requirements.lock` and `benchmarks/finance-python-requirements.lock`
using the commands in their headers. The suite checks both locks for drift
before its adapter tests.

## Performance-plan diagnostics

`scripts/measure_performance_plan.py` supplements the complete suite with an
explicit inventory for filter coercion, full-window SQL and Native SMA,
continuing history, sparse appends, batch/entity/window sensitivity, and
small-request tails. It uses the same workload adapters and thread settings
for both release wheels. The separately named `filter_uint64_modulo` query
does not replace the original `filter` query. Native warm cases retain their
partial-window semantics and advancing cursors; they do not substitute for
the empty-state full-window comparison.

```bash
python -m scripts.measure_performance_plan --group all --list
python -m scripts.measure_performance_plan \
  --baseline-build target/performance/baseline-build.json \
  --candidate-build target/performance/candidate-build.json \
  --group core --root target/performance/core-results
```

The explicit `entity-parallel` group compares the predeclared warm
H64k/A64k/E64/B64k dual-SMA target and same-shaped single-SMA control using
two rounds of ten pairs. `entity-parallel-tail` selects exactly those same
workloads with three fresh process pairs and 1,000 appends per pair. Both
groups are additional to `all`; the original small-append `tail` inventory
remains intact. Use the matched serial-route release as the baseline for
independent entity-parallel evidence, with owner initialization on both sides.

```bash
python -m scripts.measure_performance_plan --group entity-parallel-tail --list
python -m scripts.measure_performance_plan \
  --baseline-build target/performance/entity-control-build.json \
  --candidate-build target/performance/candidate-build.json \
  --group entity-parallel-tail --root target/performance/entity-tail-results
```

This tail group collects 3,000 samples per revision and workload, with the
same complete Arrow timing boundary and advancing state as the median group.
It reports descriptive tail quantiles and first-sink latency; its existence
does not establish that the parallel route ran, that tails improved, or that
the target median gate passed. Retain separate path-use, lifecycle, skew and
memory evidence for the final candidate.

The build records identify the clean source commit/tree, release profile,
features, compiler and lockfile, and the wheel and extracted native paths and
SHA-256 hashes. The controller verifies the wheel/native relationship and
the module actually imported by each worker. Keep these records with the
original release build logs; a manually asserted clean flag is not build
provenance. Core-only workers inspect NumPy and PyArrow without importing
unmeasured external engines.

Every warmup and measured output is also compared directly between revisions
through temporary Arrow IPC files outside timing. Schema metadata, validity,
identities, payloads, row counts and special-value classifications must agree;
finite values retain the workload's `1e-10` tolerances. SQL output is aligned
by its existing unique key outside timing; Native delivered order is preserved
and checked directly. Files are removed after each pair to bound retained
comparison data.

Warm completion also checks the sink's total delivered rows and rejects any
extra table after EOF. Terminal global or rolling-metric overflow, unfinished
callback observations and inconsistent exclusive-stage sums invalidate the
evidence. Different-binary candidate SQL diagnostics must demonstrate the
expected COUNT/AVG physical rewrite or UInt64 filter predicate; a successful
query returning the right values through fallback is not path-use evidence.

Core and sensitivity cases use two fresh process pairs with ten alternating
AB/BA pairs per round and the suite's exact median confidence interval.
Tail cases use three fresh process pairs with 1,000 appends each, retaining
all samples and reporting P50/P95/P99 separately from median confidence
intervals. Tail quantiles remain descriptive; a median interval does not
establish a tail-latency improvement. Identical-wheel runs are explicitly
labeled harness self-checks. Missing cases and failed correctness remain
errors, and inconclusive timing is not a passed improvement gate.
Every worker response and comparison is journaled outside timing, and each
completed round is saved before the next begins. A later failure retains
earlier raw samples and any failed Arrow comparison files for diagnosis.

## Moved sections

The following section links lead to the table engine documentation.

<a id="streaming-operator-examples"></a>

[Streaming operator examples](table-engine/benchmarks.md#streaming-operator-examples)

<a id="single-batch-cross-section-order"></a>

[Single-batch cross-section order](table-engine/benchmarks.md#single-batch-cross-section-order)

<a id="asof-settlement-measurements"></a>

[ASOF settlement measurements](table-engine/benchmarks.md#asof-settlement-measurements)

<a id="join-materialization-measurements"></a>

[Join materialization measurements](table-engine/benchmarks.md#join-materialization-measurements)
