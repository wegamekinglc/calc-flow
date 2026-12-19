# Compact grouped SQL state and synchronous checkpoints

Compare `5ed9b9bac65dc985efa845a8ad948febdeb2563f` with the committed
implementation on `feature/managed-sql-export`. Record both commits and
the SHA-256 of the isolated timing and allocation binaries before sampling.
Use Rust 1.95.0, the same Cargo.lock, release optimizations, LTO off and
16 codegen units. Estimate 3 to 10 minutes per build separately.

Use the maintained stream_sql_aggregate oracle and query with 16,384
inputs, periodic null keys and values, and 16,222 groups. All four cases
use a fresh operator per call on CPU 20. The synchronous compact checkpoint
entry point runs the same prepare_checkpoint_work and installation used
by the managed SQL worker. This excludes queueing, persistence, barrier
alignment and end-to-end job latency.

- Initial push exercises allocation of signed integer state and the first
  cumulative output.
- Update the first 4,096 inputs after a full checkpoint. This exercises
  existing groups, rollback records and cumulative output.
- Capture a full checkpoint after the first push to measure two exported
  record batches and synchronous IPC encoding.
- Capture a delta after the same update to measure selected group charges
  and sparse export. Assert the extra group segment.

Validate each cumulative output, unchanged capture reuse, restored output
with empty input and a new row, and exact checkpoint and recovery hashes
across builds. Time only the indicated push or capture. Record caller
thread peak, bytes allocated and net live bytes in separate allocation
binaries. Net live bytes include the emitted output or returned capture
and any state retained by the operator. They can also reflect releases
during an update. Inspect the full process high-water mark separately.

Use two rounds per case with opposite starting orders. Run one warmup pair
and ten alternating pairs per round, averaging eight calls per observation.
Keep every sample. Report block p50, p95 and operations per second. Use
the repository paired verdict. Hold on a regression, inconclusive timing,
higher p50 or p95, or lower throughput. No retries for noise. Limit all
measurement including setup, oracle checks, recovery and cleanup to 440
seconds. Use empty per-arm directories under target.

```bash
d=.codex/artifacts/analysis/managed-sql-export-20261219
bash "$d/build.sh" base 5ed9b9bac65dc985efa845a8ad948febdeb2563f
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 430s python "$d/measure.py" >target/managed.jsonl
```
