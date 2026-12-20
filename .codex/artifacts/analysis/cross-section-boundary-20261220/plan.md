# Join reversed cross-section runs in one pass

Compare the committed candidate on `feature/cross-section-boundary` with
`1bc2be022341e9604e5dcdd0e5d8e7765f019509`. Use Rust 1.95.0, Cargo.lock,
16 release codegen units and LTO off on both sides. Estimate 3–10 minutes per
build separately. Check both probe sources and record executable hashes.

The 4,096 pending B rows share a timestamp with the first 4,096
incoming A rows. A further 4,096 C rows advance time. Measure the
columnar boundary merge and compare all rows, keys, timestamps,
sequences and values to the independent A, B, C concatenation.
No other tie distribution or watermark processing is timed.

Run `boundary` with the paired SQL driver on CPU 20.
Use two rounds with opposite starting orders. Warm up one pair and take
ten alternating pairs per round with 12 calls per observation. Retain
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
d=.codex/artifacts/analysis/cross-section-boundary-20261220
bash "$d/build.sh" base 1bc2be022341e9604e5dcdd0e5d8e7765f019509
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 200s python3 "$d/measure.py"
```
