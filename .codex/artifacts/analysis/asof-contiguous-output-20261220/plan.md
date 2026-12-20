# Copy contiguous ASOF output without row indices

Compare the committed candidate on `feature/asof-contiguous-output` with
`1bc2be022341e9604e5dcdd0e5d8e7765f019509`. Use Rust 1.95.0, Cargo.lock,
16 release codegen units and LTO off on both sides. Estimate 3–10 minutes per
build separately. Check both probe sources and record executable hashes.

Measure the contiguous left output operation in the native ASOF probe
for 128 runs of 8,192 rows. Dense uses UInt64 and nullable uses a
non-byte-aligned UTC timestamp range. Keep the last output and compare
values, validity, type and detached backing with the initial selection.
This isolates materialization from the unchanged ASOF index and lookup.

Run `dense` and `nullable` with the paired SQL driver on CPU 20.
Use two rounds with opposite starting orders. Warm up one pair and take
ten alternating pairs per round with 4 calls per observation. Retain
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
d=.codex/artifacts/analysis/asof-contiguous-output-20261220
bash "$d/build.sh" base 1bc2be022341e9604e5dcdd0e5d8e7765f019509
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 200s python3 "$d/measure.py"
```
