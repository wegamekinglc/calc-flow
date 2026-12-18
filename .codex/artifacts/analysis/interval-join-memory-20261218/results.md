# Deferred interval Join results

The [paired plan](plan.md) compares main `9c19cdc63872b4a6e59107a4678d79a4825161c7`
to `dee0522d4095f157c31da067c85c6f0c44cfda74` using
separate counting and timing binaries. The [raw observations](final.jsonl.gz)
contain the source IDs, SHA-256 digests, warmups, waits and process readings.
Release builds took 7m29s and 3m24s. The final measurement took 20.60 s.
The earlier [held implementation](initial.jsonl.gz) had uncertain first
emission timings and slower multi-run completion. The second implementation
also compresses uniform windows and builds mixed-run coordinates directly.

All four workloads improved for first emission and completion. Each p50 and
p95 describes 20 block means, each over 24 fresh right pushes. These are not
single-request percentiles. Timings include consumer validation of all
262,144 pairs. The yielding consumer held two prior batches and waited a
median of 25.66 → 24.13 microseconds per push. There is no task queue in
the direct operator benchmark.

| Case       | Peak bytes        | Saved  | First p50 ms    | First p95 ms    | Total p50 ms  | Total p95 ms  | M rows/s       |
|------------|-------------------|--------|-----------------|-----------------|---------------|---------------|----------------|
| Fast       | 402,608 → 352,216 | 12.52% | 0.1156 → 0.0804 | 0.1205 → 0.0834 | 3.792 → 2.667 | 3.942 → 2.731 | 68.67 → 98.31  |
| 64-row cap | 244,760 → 156,680 | 35.99% | 0.0695 → 0.0472 | 0.0822 → 0.0586 | 7.648 → 6.047 | 9.448 → 7.401 | 32.07 → 40.46  |
| Yielding   | 798,384 → 747,928 | 6.32%  | 0.0988 → 0.0532 | 0.1049 → 0.0571 | 2.973 → 1.846 | 3.064 → 1.956 | 89.31 → 140.60 |
| Two runs   | 453,816 → 403,472 | 11.09% | 0.1386 → 0.1129 | 0.1613 → 0.1187 | 4.846 → 4.094 | 5.117 → 4.278 | 54.00 → 63.80  |

Elapsed time intervals compare the candidate to main within each round.

| Case       | First R1           | First R2           | Total R1           | Total R2           |
|------------|--------------------|--------------------|--------------------|--------------------|
| Fast       | -36.04% to -27.55% | -35.86% to -20.81% | -31.33% to -27.41% | -32.27% to -28.84% |
| 64-row cap | -35.50% to -22.78% | -37.16% to -20.43% | -24.17% to -18.20% | -20.78% to -18.64% |
| Yielding   | -50.45% to -44.28% | -48.48% to -44.33% | -37.02% to -35.15% | -38.60% to -35.87% |
| Two runs   | -25.59% to -15.15% | -20.25% to -15.27% | -18.73% to -13.90% | -18.49% to -11.61% |

Peak bytes are live allocator increments during one right push with the left
side already loaded. They reproduced exactly in both rounds, including the
consumer's output buffers. Stream state charges and delivery rules are
unchanged. Do not infer an overall RSS reduction. Process high water varied
from 112 KiB lower to 540 KiB higher. For two runs it grew 512 and 540 KiB,
while end-of-round anonymous RSS fell 76 KiB in both rounds. For the yielding
consumer high water grew 152 and 368 KiB and anonymous RSS grew 92 and 88
KiB. These counters do not identify the cause of the residual difference.
The workloads cover full windows on dense keys. Sparse probes, single
matches, variable-width outputs, storage and recovery were not timed.
