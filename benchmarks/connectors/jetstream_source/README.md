# Managed JetStream source benchmark

This profile measures an optimized native runner consuming a dedicated
JetStream durable pull consumer. The manual case contains four messages with 128
JSON rows each. The worker waits for one durable checkpoint per broker
message. Collection timing includes opening the native source, decoding,
and publishing the four checkpoints with their broker ACKs.

The NATS CLI publishes deterministic values and independently fetches the
stored message bytes before measurement. For each run it verifies the
consumer's ACK floor and pending count. The harness checks every Arrow row
against the stored values. The [fixed plan](plan.json) runs one warmup and
ten samples with a fresh consumer and checkpoint directory for each sample.
The parent revision has no equivalent JetStream source, so this profile
reports absolute results.

From the repository root, build the worker and use an isolated local
JetStream-enabled broker. The suite uses NATS 2.15.3 and CLI 0.5.2.

```bash
CARGO_TARGET_DIR=target/jetstream-release \
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --no-default-features \
  --features jetstream --example jetstream_source_benchmark

timeout 300s python -m benchmarks.connectors.jetstream_source.run \
  --binary target/jetstream-release/release/examples/jetstream_source_benchmark \
  --nats "$(command -v nats)" --server nats://127.0.0.1:14222 \
  --cpu "$JETSTREAM_ENGINE_CPU" --output target/benchmark-results/jetstream-source/profile
```

Add `--periodic` and set `--output target/benchmark-results/jetstream-source/periodic`
to measure one 128-row message using the 30-second project interval. The worker
waits for the first completed checkpoint without calling `trigger_checkpoint`.
The CLI verifies the durable ACK after each run. The periodic profile runs one
warmup and two samples. Its elapsed time includes the wait for the timer.
The two profiles have different message counts and produce separate reports.
Compare runs within the same profile.

The complete benchmark suite invokes both profiles at 06:00 and 18:00
Asia/Shanghai. It archives fixture values, each worker's output and process
measurements, the independent CLI observations, and source and executable
hashes.

The [local observations](evidence/README.md) include sample measurements,
independent ACK evidence, and exact build provenance.
