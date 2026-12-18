# Fresh stream ASOF positions

The right input currently builds one temporary vector of all row positions
before splitting them into key buckets. Derive positions from the row index
and keep the persistent payload and identity indexes, duplicate checks,
checkpoint order and conservative budget unchanged.

## Measurement plan

Compare main `e938a39296cae34cac8058dc08a926a946ed6204` with the
implementation on `feature/asof-stream-memory`. Record the two commits and
binary SHA-256 digests before timing. Allow 4–10 minutes per release build
separately. Use Rust 1.95, the same lock file and release settings, Linux
CPU 20, a single-thread Tokio runtime and no concurrent build.

Reuse the stream ASOF benchmark fixtures, oracle, watermark and job. Both
cases push 65,536 ordered right rows and 4,096 left rows into fresh state,
then settle at the same frontier. Uniform input distributes the new
positions across 32 keys. Skew input sends 90% to one key to exercise
uneven growth. Equal right timestamps require the last sequence to win.
Verify all output rows, chunk limits, retention, eviction and watermark.
Do not infer anything about restore, unordered input or a running service
from these two workloads.

Use two independent rounds per case and a fresh process per arm and
round. Capture right admission peak and cumulative allocated bytes on
a separate untimed checked call. Before collecting any observations,
split the probes into separate executables. The counting allocator can
change the cost of growing buckets even outside the measurement window.
Verify the timed executable has no allocation-counter symbols, and run
memory checks in separate processes. Warm up one pair in the timing workers. Measure ten alternating
pairs per round, reversing initial order in round two. Every observation
averages 48 calls, including validation. Time right admission, first
output and completion through the watermark. Exclude fixture and operator
construction. Report block mean p50 and p95, sustained input rate, and
process RSS and high water in KiB. Use the maintained paired median
intervals and verdict for each timing. Hold for regressions, inconclusive
comparisons or adverse p50, p95 or sustained rate. Do not add samples.
Budget 600 seconds total including workers, fixtures, memory checks,
warmup, timing, validation and cleanup.

## Shared right indexes

Hold the [initial version](initial.jsonl.gz) at
`f66273b7e22946beff8a3ae8f333ea2ea57e5ba9`. Hot-key right admission
p50 increased from 2.435 to 2.554 ms and completion p95 increased from
3.074 to 3.294 ms. All three hot-key comparisons were inconclusive.
Uniform keys improved on all three timings. Keep every observation separate.

The next implementation shares the immutable positions when right
payloads and identities have the same rows and separates the columns when
the two live prefixes diverge. Verify independent eviction, appending,
duplicate checks and unchanged logical charges in tests. Reuse the same
baseline binaries, probe source, two cases, CPU, 48 calls per observation,
one warmup pair, ten alternating pairs per round, two independent rounds,
separate allocation measurements and all gates above. Allow 4–10 minutes
for the new candidate build and 600 seconds in total for this comparison.
Record the candidate commit and both executable digests before sampling.
These timings cover fresh admission and settlement only.

## Signed sequence encoding

Hold the [shared-position version](shared.jsonl.gz) at
`1e2929cc7f827e3b6799ecef5924df2952fd50f1`. Both workloads reduced
the admission peak. Hot-key completion p50 rose from 2.900 to 2.951 ms
and throughput fell from 24.01 to 23.55 million input rows/s. Its
paired changes remained inconclusive. The follow-up commit `88edf9cc`
tightened one test assertion without changing the measured code.

The next admission change directly constructs canonical Arrow binary
rows and 32-bit offsets for a single non-null signed 64-bit sequence.
This removes generic intermediate row offsets and keeps encoding at
admission so the first checkpoint does not inherit extra work. Both
workloads have that sequence layout with equal right-side timestamps.
Test byte equality with RowConverter, memory charge, slices, extrema,
ordering, duplicate checks, fallback and restore.

Use the same independent baseline binaries and unchanged probe, inputs,
timers and gates. Freeze the new commit and digests before timing. Keep
two rounds of ten alternating pairs and one warmup pair per round, with
48 calls per observation and the same separate allocation measurement.
Allow 4–10 minutes for the release build separately, and 600 seconds
total for the comparison. Do not add samples or pool previous results.

## Typed signed sequences

The [direct encoding candidate](signed.jsonl.gz) at
`877539fd841a034805808e8b363e5a1214a4159d` confirmed a hot-key
regression. Completion rose by 14.22% and 15.01% in the two rounds.
Do not merge it. A separate [fault diagnostic](faults.jsonl) measured
the same hot-key case on CPU 20 via Linux /proc process statistics.
It used one 48-call warmup block and one 48-call observed block per
version, with no timing interpretation. The comparison took about a
second of a 30-second budget. Minor faults per call rose from 737 to
1,081, with no major faults. This suggests extra page churn but cannot
attribute the timing difference to a single cause.

Test a different storage strategy. Preserve the signed values already
owned by the compacted input, compare them directly, and materialize
canonical bytes for checkpointing. Preserve the existing cold eviction
allocation bound by keeping a single identity representation. Reuse the
run timestamp buffer at capture and pack liveness bits without copying
the two boolean columns. Rebuild
both arms and check the typed values against old binary checkpoints.

In addition to the same uniform and hot-key admissions, measure the
new first-capture work explicitly. A third hot-key workload captures
a synchronous checkpoint immediately after right admission. Time that
operation separately and include it in first output and completion.
Check segment lengths across all calls and both arms. In the untimed
allocation process also restore before continuing and validate every
output row. Do not pool the three cases or earlier candidates.

Compare e938a392 to the next implementation on this branch. Record the
exact commits and digests before starting. Retain CPU 20, release builds,
the existing separate allocator process, 48 calls per observation,
one warmup pair and ten alternating pairs per round for two rounds.
Apply the same gates to every timing including checkpoint time. Budget
600 seconds including all setups, verification, warmups and cleanup.
Estimate 4–10 minutes per build separately. Do not extend the experiment.

## Checkpoint IPC allocation

The [typed version](typed.jsonl.gz) at
`bdca4a21d69a18867c4d1c59c4d15f59617d03db` reduced both admission
peaks and improved the two workloads without checkpoints. The first
checkpoint itself regressed by 9.32% and 7.56% in the paired rounds,
despite lower overall completion time. Hold that revision.

Replace the growing IPC scratch buffer and full segment clone with
Arrow stream buffers, a checked length and one exact allocation. Test
the old stream framing byte for byte, retained capacity, bounded
allocation and errors at the byte limit. The capture workload measures
this path. Uniform and skewed admission without capture remain controls
for the previous changes and hot-key regression.

Compare the same rebuilt main e938a392 executables and the reviewed
candidate using the same probe and three workloads. Record both commits
and binary hashes before starting. Use the same fixed warmup and ten
alternating pairs per round, 48 calls per observation and two independent
rounds. Keep the separate allocation workers, full output oracle,
restored result validation and snapshot length checks. Apply the gates
to each timer including the first checkpoint. Allow 4–10 minutes for
the candidate release build and 600 seconds total for the comparison.
Keep prior results separate and do not add observations.

## Results for the single-allocation IPC path

[Raw observations](final.jsonl.gz) compare the release binaries at
`e938a39296cae34cac8058dc08a926a946ed6204` and
`80411e5238682f69c5a1192eb777a4a51651aa4c`. The builds took 2m46s
and 2m50s separately. Measurement and checks took 23.08 seconds. The
compressed JSON Lines file includes build hashes, allocation data, paired
samples, intervals, summaries and snapshot lengths. Timings are in
nanoseconds per call averaged over each 48-call block. The summary uses
milliseconds. Allocation counts are bytes and process memory is in KiB.

- Admission peak allocated bytes decreased from 6,499,760 to 3,551,804
  on uniform keys and from 7,465,616 to 3,551,804 on hot keys.
- Median completion fell from 2.956 to 1.988 ms on uniform keys, 3.012
  to 2.567 ms on hot keys and 5.664 to 4.960 ms with the checkpoint.
  Both rounds improved for admission, first output and completion.
- The first checkpoint verdict was `no-confirmed-regression`. Its
  p50 fell from 3.164 to 3.036 ms and p95 from 3.400 to 3.092 ms.
  Paired changes were -2.53% [-4.59, -1.30]% and -7.07%
  [-8.76, -5.58]%. Both versions wrote 3,754,640 segment bytes.
- Process high water fell in all cases. End-of-round RSS varied.
  In the second uniform round the candidate retained 356 KiB more RSS.

These operator measurements cover fresh ordered runs. They do not time
managed storage, repeated identity-only captures after cold eviction,
or restore itself. The capture case restores in the untimed check.
Earlier measurements with only two cases used the probes at the indicated
commits. Each change was measured separately.

## Replay

From the repository root with Python 3.13 and the required Rust dependencies
cached, set `CANDIDATE` to the reviewed commit. The archives and binaries
are created in fresh target subdirectories.

```bash
d=.codex/artifacts/analysis/stream-asof-positions-20261218
bash "$d/build.sh" base e938a39296cae34cac8058dc08a926a946ed6204
bash "$d/build.sh" candidate "$CANDIDATE"
PYTHONPATH=. timeout -k 4s 594s python "$d/measure.py" >target/stream-asof.jsonl
```
