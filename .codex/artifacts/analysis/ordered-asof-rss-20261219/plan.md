# Ordered ASOF result buffers

Compare main `573d031d25784197898e656863f56cb90ccb3716` with the committed
production candidate on feature/ordered-asof-rss. Use the existing
[ASOF measurement](../asof-input-memory-20261218/measure.py) with the three
ordered paths only. Keep every observation, including outliers. Run
two independent rounds with one warmup pair, ten alternating AB/BA pairs
and reversed starting order. Pin the processes to CPUs 20, 22, 24 and 26,
with four threads. Use the existing result oracle, left sequence, output
chunk and physical plan checks for all three cases.

- Ordered 1,000,000 rows per side reproduce the earlier RSS increase and
  exercise aligned tiles. Use 24 calls per observation.
- Swapping adjacent keys within timestamps on both sides of 128,000 rows
  exercises the winner map, with 24 calls per observation.
- Review identified a potential second scan when the last group of a tile
  diverges. The new prefix reuse code therefore needs a separate control
  before sampling. Swap just the final two keys per 8,192-row output tile
  on each side, including the final tile of each input batch. Use 128,000
  rows and 48 calls per observation.

Report median and p95 of block means, throughput, median hot peak RSS,
cold peak increments, anonymous and file-backed memory. Use the maintained
paired rule and hold regressions, inconclusive timings and adverse median,
p95 or throughput. Cap total elapsed time including checks at 365 seconds.
Estimate release builds separately at 3 to 10 minutes per arm. No retries
for noise. Record both Git revisions and binary hashes before sampling.

Build the base and candidate in separate source trees with the same
Cargo.lock, rustc 1.95.0, release LTO disabled, 16 codegen units, and
benchmark-internals, using the [existing build instructions](../asof-input-memory-20261218/plan.md).
Keep the two isolated Python packages in target/base and target/candidate.
Run from the candidate checkout with the benchmark dependencies installed.

```bash
d=.codex/artifacts/analysis/ordered-asof-rss-20261219
python "$d/fixture.py"
PYTHONPATH=. python target/ordered.py > target/ordered.jsonl
```

## Revision after the permutation controls

Hold `7e73991f644d5236febed4bfba0d9845b4851a53`. The adjacent
permutation had a higher median and p95, and both permutation controls
were inconclusive. Keep that run separate. Do not add observations.

The revised candidate checks aligned key ranges by their Arrow bytes and
relative string offsets, reuses uniqueness across repeated timestamp groups
and handles distinct unsorted keys. This changes the algorithm exercised by
all three workloads. Reuse the frozen baseline, CPU set, workloads, call
counts, samples, ordering, correctness checks and acceptance rules above.
Measure the new code once with the remaining 250 seconds of the original
365-second allowance. The initial run took 100.03 seconds. Allow another
3 to 10 minutes for the release build separately.
