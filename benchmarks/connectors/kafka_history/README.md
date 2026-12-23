# Finite Kafka history benchmark

The optimized Rust worker compiles and collects a normal batch Project,
projecting the partition and record IDs from exact JSON values. The profile
measures collection through the retained range's exclusive stable end. The
recorded collection interval includes checking the topic policy, obtaining
offset bounds, decoding and assembling projected Arrow output. Whole-process
wall time, user and system CPU time, and maximum resident memory are also
recorded.

The [fixed plan](plan.json) exercises one partition and two partitions of a
dedicated Kafka 3.9 topic. Each partition contains 2,048 deterministic JSON
values. Each requested range starts at offset 1. Each case uses one warmup
and ten measured samples with the same immutable fixture. The runner validates
that both assigned partitions are empty before writing. It then validates the
generated fixture by reading every partition through kcat with
`read_committed`. Every warmup and sample must match the independently read
values in order within each partition. Parallel scans can return partitions
in any order. The runner groups rows by partition for comparison and
`values_sha256`, while `rows.csv` and `csv_sha256` retain the original delivery
order. No CDC or streaming benchmark supplies an equivalent
historical-collection baseline, so this profile reports absolute latencies.

Run from the repository root with Rust 1.95, Python, kcat and a freshly
created two-partition Kafka fixture topic with effective
`cleanup.policy=delete`. Use a broker dedicated to this benchmark and the
same Python and Rust builds on any hosts whose results you compare.

```bash
CARGO_TARGET_DIR=target/kafka-history-build \
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --no-default-features \
  --features kafka --example kafka_history_benchmark

timeout 300s python -m benchmarks.connectors.kafka_history.run \
  --binary target/kafka-history-build/release/examples/kafka_history_benchmark \
  --kcat "$(command -v kcat)" --broker 127.0.0.1:9092 --topic "$KAFKA_HISTORY_TOPIC" \
  --cpu "$KAFKA_HISTORY_ENGINE_CPU" --output target/benchmark-results/kafka-history/profile
```

The complete benchmark suite runs the profile at 06:00 and 18:00 Asia/Shanghai
with a fresh fixture. Its artifacts contain the independently read inputs,
raw output rows, sample CPU and timing data, and executable and source hashes.

The [current Kafka 3.9 results](evidence/review/README.md) include verified
samples, process measurements, and exact build provenance. The
[earlier measurements](evidence/README.md) are retained with their original identities.
