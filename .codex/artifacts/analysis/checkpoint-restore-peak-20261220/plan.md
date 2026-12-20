# Share the selected manifest with checkpoint restore workers

Compare the committed candidate on `feature/checkpoint-restore-peak` with
`1bc2be022341e9604e5dcdd0e5d8e7765f019509`. Use Rust 1.95.0, Cargo.lock,
16 release codegen units and LTO off on both sides. Estimate 3–10 minutes per
build separately. Check both probe sources and record executable hashes.

Measure the v4 manifest handoff and in-memory opaque snapshot restore
using a 128-operator directory. Restore one operator or all operators.
Check metadata and empty segment sets for each snapshot. No data blocks
or persistence. Exercise the same selected manifest ownership and opaque
adapter as the reader, excluding manifest selection, I/O, thread dispatch
and operator installation. Keep preflight and restore ordering unchanged.

Run `single` and `all` with the paired SQL driver on CPU 20.
Use two rounds with opposite starting orders. Warm up one pair and take
ten alternating pairs per round with 8 calls per observation. Retain
all pairs. Run the allocation counter separately. Report caller peak,
cumulative allocated bytes and whole-worker high-water RSS. Allow 240
seconds including preflight, startup, warmup, checking and cleanup.
Keep the process timeout at most 200 seconds.

Hold if any paired result is inconclusive or a regression, pooled p50
or p95 increases, throughput drops or memory savings are absent.
Do not pool revisions or retry timing to change a verdict.

From the repository root run the following commands with the same Cargo
target directory. The probe only modifies temporary Git archives.

```bash
d=.codex/artifacts/analysis/checkpoint-restore-peak-20261220
bash "$d/build.sh" base 1bc2be022341e9604e5dcdd0e5d8e7765f019509
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 200s python3 "$d/measure.py"
```
