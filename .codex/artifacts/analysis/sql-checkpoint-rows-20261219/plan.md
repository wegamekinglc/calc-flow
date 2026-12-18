# Keyed asynchronous SQL checkpoints

Use the maintained stream_sql_aggregate query, fixture, snapshot validation,
checkpoint reuse check and recovery oracle on a current-thread Tokio runtime
pinned to CPU 20. Compare `165234bec562be55d865e039095727d0c2335b18` to
the committed feature/sql-checkpoint-rows implementation. Freeze both
revision IDs and the SHA-256 of each executable before measurement.
Use 16,384 input rows with distinct integer keys except for periodic nulls.
The full case measures the first prepare and capture, spanning two Arrow
records. The delta case measures another prepare and capture after updating
the first 4,096 inputs. The changed subset stays below half of the groups.

Time only direct Rust asynchronous prepare plus capture, with fresh state for
every call. This excludes the managed worker path. Verify each result against the maintained oracle and verify
recovery with an empty input and a new row. Compare the complete checkpoint
and recovery hashes between arms. Use separate allocation-counter executables
for caller-thread live peak and total bytes. These exclude blocking-worker
allocations and include the caller's part of preparing the capture. Observe
process RSS separately. Do not time counted executables.

Use one warmup pair and ten alternating pairs per round, two independent
rounds with reversed starting order. Each sample averages four captures.
Report p50 and p95 of block means and captures per second. Retain all pairs.
Apply the maintained paired verdict and hold on regression, inconclusive
timing or adverse p50, p95 or rate. No additional samples for noise.
Limit the entire measurement including setup and recovery to 220 seconds.
Allow 3–12 minutes per release build separately.

Run from the candidate checkout with Rust 1.95.0 and the Python benchmark
environment. Use the same Cargo.lock, empty per-arm directories and either
fresh Cargo targets or the source checks in the script.

```bash
d=.codex/artifacts/analysis/sql-checkpoint-rows-20261219
bash "$d/build.sh" base 165234bec562be55d865e039095727d0c2335b18
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. python "$d/measure.py" > target/checkpoints.jsonl
```
