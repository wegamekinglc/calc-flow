# Grouped string keys

Compare `cfa03b702361ac62a17a34d3cff35f26518b75fa` against the committed change
on `feature/grouped-string-keys`. Build separately using Rust
1.95.0, the same lockfile and release options (16 codegen units, no LTO).
Estimate 3–10 minutes per build plus any queueing. Record both revisions
and executable hashes. Verify identical probe sources.

Measure two single-key SQL SUM snapshots over 8,192 distinct 17-byte
UTF-8 identifiers. Time process_data through output collection on a fresh
operator to include new keys, then independently on an operator seeded
with the same keys to isolate existing-key updates. Verify key order,
all sums, and exact checkpoint bytes. The cases do not measure multi-key
joins or external sinks.

Use the existing paired SQL aggregate driver on CPU 20. Each of two rounds
starts in the opposite order with one warmup pair and ten alternating
pairs, averaging 4 calls per observation. Keep every sample. In a separate
binary measure caller-thread peak and total allocations. Worker lifetime
high-water RSS includes the fixture and verification. Check every output
and compare checkpoint digests outside the timer.

Hold for a paired regression, inconclusive result, increased pooled p50
or p95, or lower throughput. No noise retries. Limit the entire comparison
including setup, preflight, warmups, verification and cleanup to 240 seconds.

```bash
d=.codex/artifacts/analysis/grouped-string-keys-20261219
bash "$d/build.sh" base cfa03b702361ac62a17a34d3cff35f26518b75fa
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 220s python "$d/measure.py" >target/results.jsonl
```

## Packed storage revision

The boxed-key version at `14f32d6f72a316793891070e36b3942fab0cb8f2` increased
initial p95 by 7.29% and both timing verdicts were inconclusive. Keep its
samples separately. A focused allocation test found 8,249 allocations for
4,096 short keys. Replace per-key text allocations with pages and use bulk
copies for full valid snapshots in group order. Recheck both cases against
the same frozen baseline with the original probes, sample counts and gates.
No pooling or extra samples. The earlier run took 3.58 seconds plus
preflight. Limit this revision to 180 seconds including setup and cleanup
within the original 240-second budget. Use a 160-second process timeout.

## Single string routing

Packed keys still allocated 49,152 temporary bytes for 4,096 repeated
groups. The packed version had inconclusive timings and a 1.31% increase
in update p95. Remove the separate array of partial hashes during single
unfiltered string routing. Exercise both empty and pre-seeded stores
with the same two workloads, hashes, counts and rule. Compare only with
the original baseline. The previous two comparisons took 5.64 seconds
of sampling plus preflight. Allow 120 seconds for this revision including
setup and cleanup within the original 240 seconds. Set a 100 second
process timeout. Keep all three result files distinct.

## Page capacity and rollback

The single-pass routing revision left spare page capacity unbounded by
the key charge. Appending one byte to 65,535 bytes could double capacity.
The focused key birth test also retained 581,356 bytes, above the boxed
version's 552,436 bytes. Check the capacity of a nearly full page and
rollback to a short prefix. Replace per-key lengths with offsets and
bound the spare capacity of the open page.

The first three versions took 7.20 seconds of sampling plus preflight.
Keep them separate. Compare the corrected storage once using the same
two workloads, frozen baseline, pair counts and hold rule. Allow 90 seconds
including setup and cleanup within the original 240 seconds. Use a
75-second process timeout. No added samples or timing retries.

## Composite key charges

The first bounded implementation retained 732 bytes for a single row of
four empty strings against a 456-byte key charge. No timing was collected
for that revision. Keep the paged representation for one string column.
Use per-value storage for composite keys, covering the initial allocation,
large strings, rollback and logical charges in the focused tests. The
two timed cases, 75-second timeout, remaining 90-second budget and
hold criteria above apply to the corrected single-key implementation.
The composite fallback has functional and allocation checks only.
