# Buffer SQL RANGE peer fragments until their group closes

Compare the committed candidate on `feature/sql-range-peers` with
`1bc2be022341e9604e5dcdd0e5d8e7765f019509`. Use Rust 1.95.0, Cargo.lock,
16 release codegen units and LTO off on both sides. Estimate 3–10 minutes per
build separately. Check both probe sources and record executable hashes.

Exercise the physical SQL SUM RANGE kernel through finish with 32 inputs
of 1,024 rows. A single peer spans all batches in peers. In advance,
each batch has its own timestamp outside the preceding interval. Check all
sums, entities, timestamps and row counts outside timing. Include input
retention, expiration and production of the output arrays inside timing.
This comparison excludes SQL planning and downstream consumers.

Run `peers` and `advance` with the paired SQL driver on CPU 20.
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
d=.codex/artifacts/analysis/sql-range-peers-20261220
bash "$d/build.sh" base 1bc2be022341e9604e5dcdd0e5d8e7765f019509
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 200s python3 "$d/measure.py"
```
