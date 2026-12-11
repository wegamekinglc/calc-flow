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
