# Retained SQL slices

Compare `cfa03b702361ac62a17a34d3cff35f26518b75fa` against the committed change
on `feature/sql-arrow-detachment`. Build separately using Rust
1.95.0, the same lockfile and release options (16 codegen units, no LTO).
Estimate 3–10 minutes per build plus any queueing. Record both revisions
and executable hashes. Verify identical probe sources.

Measure one process_data call through collection for a retained SUM of
absolute values with a null filter. Use 128 overlapping, non-aligned
1,024-row views of one nullable 131,072-row Int64 parent. This exercises
projecting, detaching and querying fragmented primitive slices. Check the
sum against the original offset ranges and compare checkpoint bytes.
Variable-width and nested fallback timing remains outside this case.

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
d=.codex/artifacts/analysis/sql-arrow-detachment-20261219
bash "$d/build.sh" base cfa03b702361ac62a17a34d3cff35f26518b75fa
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 220s python "$d/measure.py" >target/results.jsonl
```

## Projection coverage correction

The first fixture used only the selected field. SqlProjection::resolve
returns None when every field is needed. Both versions allocated exactly
345,253 peak bytes and 3,455,458 total bytes, bypassing detachment.
Retain this inconclusive result as a control and do not repeat it.

To measure the intended path, add one unused Int64 field to the same parent.
Assert excess backing before processing and check the input array reference
count, one-column retained IPC schema, fragment count, digest and numerical
result after processing. Keep the same 128 slices, timer, paired counts and
decision rule. The earlier control took 1.08 seconds plus preflight. Allow
180 seconds for the actual projection case within the original 240 second
budget including setup and checks, with a 160 second process timeout.

## Prepaid primitive copies and aligned validity

Check the copy bound before allocating any column. Cover object overhead
when many empty columns carry no visible bytes. Base the reservation on
visible primitive data and the number of arrays instead of constructing
IPC descriptors for shared parent buffers. Preserve byte-aligned bitmap
padding exactly as the IPC writer does.

The projection comparison for the preceding copy implementation was
inconclusive. The initial control and that comparison took 2.14 seconds of
sampling plus preflight. Test the revised reservation and copy implementation
once using the same projected slice workload, counts, frozen baseline and
hold rule. Preserve the earlier evidence separately. Use a 100-second
process timeout and allow 120 seconds including setup and cleanup within
the original 240 seconds. No added samples or timing retries.

## Overlapping primitive values

Detached views may overlap one another even after dropping their original
parent. Test storing the union of overlapping primitive value ranges once.
Every record must retain its own row count, validity bits and IPC bytes.
Preserve checks on the reservation and actual backing. Non-overlapping
arrays and other layouts keep their existing path.

The new attempt uses one committed candidate descended from
`828368beceefee5734ace63001f8a6a25daa4938`. Use only the corrected
projection workload with 128 overlapping views. Verify the numerical
output, schema, number of fragments and checkpoint digest as before.

For this follow-up, use the original probe and frozen comparison at
`cfa03b702361ac62a17a34d3cff35f26518b75fa`, with the same locked
release profile. Estimate 3–10 minutes to build the candidate separately.
Reuse the verified baseline. Allow 180 seconds total for this PR including
preflight, warmup, startup, correctness checks and cleanup. Set a 150-second
process timeout. On CPU 20 use two rounds in opposite starting orders, one
warmup pair and ten alternating pairs per round, four calls per observation.
Sample allocation and RSS separately from uninstrumented timing. Keep all
samples. Hold on a paired regression, an inconclusive verdict, slower
pooled p50 or p95 or lower throughput. Do not add samples or pool revisions.
