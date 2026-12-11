# Native Python stream connector bindings benchmark

The [PR #837](https://github.com/wegamekinglc/calc-flow/pull/837) measurement
boundary starts a fresh process and ends after an independent reader
verifies the committed output. Here the control lowers an expression program,
adds explicit project-v3 settings, compiles through `Runtime` and starts the
owned runner. The candidate binds the same source and sink by logical name and
calls `Program.start_stream_async`. Both execute the same native File source,
projection and transactional Parquet sink on one optimized native module.

The case reads four deterministic files of 1,024 rows each and projects
`new_qty = qty + 1`. Each worker finishes a managed job and reports the
effective `exactly_once` delivery. The external reader checks the committed
epoch manifest's part inventory, verifies the Arrow schema, and compares
all 4,096 ordered rows with an independent oracle. First visibility ends
when the polling observer sees a committed Parquet part. Verified drain
includes terminal worker exit, manifest inspection and all row readback.
GNU time records worker CPU and peak RSS. The JSON retains the API-side
startup and complete managed-call timing separately.

One warmup per arm warms the shared fixture. The harness then measures two
rounds of ten adjacent pairs with alternating arm order. Its total budget
is ten minutes, including fixture generation, warmup, verification and process
cleanup. It uses the maintained order-statistic paired median confidence
interval and 5% regression rule. The raw evidence includes the observed
publication hashes, fixture hashes, installed native module and Python package
identities.

## Reproduce on Linux

Run from the repository root with GNU time, taskset, and an isolated Python
environment with the optimized Calc Flow package and the benchmark lock
dependencies. Use disjoint allowed engine and observer CPU masks and a fresh
output directory.

```bash
uv venv target/bench-venv
uv pip sync --python target/bench-venv/bin/python --require-hashes benchmarks/requirements.lock
target/bench-venv/bin/python -m maturin build --release --locked --out target/stream-wheels
uv pip install --python target/bench-venv/bin/python --no-deps target/stream-wheels/*.whl
taskset -c 8 target/bench-venv/bin/python \
  -m benchmarks.connectors.stream_bindings.run \
  --output target/stream-bindings-results --cpus 4
```

To validate a built benchmark release against its module and the current
checkout, pass `--release-manifest target/releases/candidate/release.json`.
The twice-daily Benchmark Suite job uses the exact candidate release wheel
for both arms and uploads the raw observations and diagnostics as
`benchmark-stream-bindings-*`.

## Optimized local result

The local samples record revision `2ac23605`. Both arms used the same Rust
1.95 release extension with LTO disabled and 16 codegen units. The observer
and workers used CPython 3.14.4 and PyArrow 24.0.0. The native build took
9 minutes 37 seconds and the measurement took 27.11 seconds. Each of the
40 timed workers delivered all 4,096 ordered rows with effective exactly-once
delivery and identical publication hashes.

| Median                 | Explicit project | Logical bindings |
| ---------------------- | ---------------- | ---------------- |
| First visible          | 492.34 ms        | 509.34 ms        |
| Verified drain         | 583.74 ms        | 599.88 ms        |
| Verified rows/second   | 7,017            | 6,828            |
| Managed startup        | 56.04 ms         | 55.97 ms         |
| Managed job completion | 122.91 ms        | 120.02 ms        |
| Worker CPU time        | 460 ms           | 490 ms           |
| Worker peak RSS        | 162.26 MiB       | 162.76 MiB       |

The paired verified-drain changes were −0.02% and +5.65%, with intervals of
[−5.82%, +12.25%] and [−9.28%, +22.30%]. The verdict is inconclusive at the
5% regression threshold.

[Raw samples](evidence/native-python-release.json) ·
[Installed Python package and native module hashes](evidence/native-python-release-source-sha256.json) ·
[Measurement host CPU data](evidence/native-python-release-host-cpu.json)

## Complexity-gate follow-up

A second optimized run used the same native extension with the revised Python
helpers overlaid. All 40 workers verified the same 4,096 rows per run with
exactly-once delivery. Median verified drain was 297.98 ms for explicit
projects and 304.98 ms for logical bindings. The paired intervals were
[−7.34%, +17.18%] and [−15.08%, +14.12%], so the latency verdict remains
inconclusive at the 5% regression threshold.

[Raw follow-up samples](evidence/complexity-followup-release.json) ·
[Follow-up Python package and native module hashes](evidence/complexity-followup-source-sha256.json)
