# Native ClickHouse snapshot formats

Both arms use the production ClickHouse snapshot source in one optimized
Calc Flow executable. JSONEachRow is the baseline, and ArrowStream is the
candidate. The same startup bound and ordered composite cursor read 65,533
rows in pages of up to 4,096. The fixture includes two unsigned cursor
columns, a nullable signed integer, a float, and a deterministic 128-byte
string that the observer compares for every row.

The measurement boundary follows
[PR #837](https://github.com/wegamekinglc/calc-flow/pull/837). First visibility
is the first completed source page. Verified drain ends after an independent
PyArrow reader matches the sealed Arrow file to exact rows returned by a
separate ClickHouse client. The observer checks that independent response
against a deterministic fixture formula. Each process starts on a fixed
engine CPU while the observer uses a different CPU. A loopback forwarding
observer counts page and control response body bytes separately. Both arms
use the same observer and sink. Reported wire bytes exclude HTTP framing.
The report records the service version and hashes the source, executable,
and logical fixture.

The fixed Linux protocol uses one warmup per format and two rounds of ten
adjacent pairs in alternating order. All fixture work, warmup, sampling,
independent verification, and cleanup share a 600-second wall-clock
budget. Building the executable is separate.

## Reproduce

Use a disposable ClickHouse listener on loopback. Supply its HTTP port and
disjoint engine and observer CPU IDs. The runner creates a dedicated
in-memory fixture table and drops it at the end. The scheduled benchmark
starts its own ClickHouse service.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --features clickhouse \
  --example clickhouse_arrow_benchmark
taskset -c 22 python -m benchmarks.connectors.clickhouse_arrow.run \
  --binary target/release/examples/clickhouse_arrow_benchmark \
  --service-port 38128 --engine-cpu 16 --output target/clickhouse-arrow-results
```

The [scheduled suite](../../../.github/workflows/benchmark-suite.yml) collects
this comparison at 06:00 and 18:00 Asia/Shanghai and retains raw observations
with source, fixture, and binary provenance for 30 days.

## Local measurement

The benchmark ran on ClickHouse 26.8.61.11 with service CPUs 12–13, engine
CPU 16, and observer CPU 22. Each measured process returned the exact
65,533 ordered rows from 16 data pages. The Rust 1.95 optimized binary used
LTO disabled and 16 codegen units. The initial build took 8m 26s, and the
incremental build of the measured executable took 7.46 seconds. The full
collection completed in 13.17 seconds, excluding builds.

| Format      | First page | Verified drain | Worker CPU | Peak RSS  | Page body bytes |
|-------------|------------|----------------|------------|-----------|-----------------|
| JSONEachRow | 45.73 ms   | 375.54 ms      | 150 ms     | 18.86 MiB | 12,815,948      |
| ArrowStream | 33.66 ms   | 196.20 ms      | 20 ms      | 12.38 MiB | 10,504,224      |

The paired verified-drain intervals were −53.00% to −46.43% and −51.31%
to −41.67%, with an improved verdict. The startup metadata queries
returned 98 response body bytes in both arms. The raw report records
measurements, fixture and source hashes, and sampled checkout `f28ca1ae`.

[Raw native measurements](evidence/native-release.json)

### After review

One repeat used the same fixture, fixed CPUs, binary profile, and 20-pair
protocol after integrating the Rust configuration and decoder lifecycle fixes.
Every sample independently verified the same 65,533 rows across 16 pages.
The sampled checkout was `cb582064`. The incremental optimized build took
2.03 seconds, and the measurement took 12.00 seconds.

| Format      | First page | Verified drain | Worker CPU | Peak RSS  | Page body bytes |
|-------------|------------|----------------|------------|-----------|-----------------|
| JSONEachRow | 41.95 ms   | 341.54 ms      | 135 ms     | 18.86 MiB | 12,815,948      |
| ArrowStream | 32.66 ms   | 177.73 ms      | 20 ms      | 12.46 MiB | 10,504,224      |

The paired verified-drain intervals were −49.55% to −43.60% and −53.95%
to −40.26%. Both support the improved verdict.

[Raw post-review measurements](evidence/native-release-reviewed.json)
