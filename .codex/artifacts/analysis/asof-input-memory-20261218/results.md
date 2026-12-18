# Batch Join results

## Ordered and interval allocations

All four workloads improved under the repository paired rule. The time and
rate columns are baseline → candidate. p50 and p95 are for block means.
Intervals compare elapsed time in two independent rounds.

| Case            | p50 ms           | p95 ms           | M rows/s       | Hot peak MiB    | Time delta R1     | Time delta R2     |
|-----------------|------------------|------------------|----------------|-----------------|-------------------|-------------------|
| ASOF reverse 16 | 107.383 → 77.530 | 122.476 → 86.174 | 9.19 → 12.64   | 340.51 → 293.59 | −35.50 to −14.63% | −32.18 to −20.29% |
| ASOF reverse 1  | 107.446 → 82.519 | 118.583 → 89.204 | 9.20 → 12.03   | 292.00 → 282.79 | −26.90 to −19.07% | −31.30 to −14.37% |
| ASOF ordered    | 14.544 → 8.503   | 15.386 → 9.109   | 68.78 → 117.88 | 300.37 → 306.19 | −43.48 to −37.93% | −44.85 to −39.63% |
| Interval        | 14.945 → 12.120  | 20.549 → 14.408  | 8.22 → 10.12   | 388.76 → 368.78 | −18.33 to −5.29%  | −33.93 to −13.14% |

The [plan](plan.md#ordered-and-interval-allocations) fixes the workloads.
The [samples](final.jsonl.gz) include both binary digests, the results of
the oracle checks and the selected plans. The baseline is main
`9c19cdc63872b4a6e59107a4678d79a4825161c7`, the candidate is
`776f886a5a89c02926333a2db82f04b6b8b33f43`. Both used the same Cargo.lock,
Rust 1.95.0 and four CPU IDs. Release builds took 10m58s and 4m01s.
Measurement including setup and teardown took 216.85 s. A subsequent
test-only correction restored 8,192 rows in the projection test. The tail
test uses 8,193 rows for a full chunk and one remaining row.

For reverse 16, the two cold peak increments fell from 97.45 and 97.81 MiB
to 33.96 and 34.02 MiB. For interval they fell from 98.80 and 98.79 MiB to
71.52 and 71.54 MiB. Hot peaks are median per-call process high water marks
and include validation artifacts retained by the allocator.

**Ordered ASOF used more process RSS.** Its hot peak increased by 5.81 MiB.
At return the median file-backed RSS rose from 107.83 to 114.02 MiB while
anonymous RSS moved from 192.52 to 192.17 MiB. Anonymous RSS varied by round.
The cold anonymous increments were 8,024 and 8,052 KiB on main versus 8,048
and 8,016 KiB on the candidate. File-backed growth on the first call was
22,272 versus 25,916 KiB in both rounds. The aligned-key test bounds peak
allocator usage below 32 KiB compared with 317,472 bytes on the previous
implementation. This local reduction did not lower overall ordered RSS.

The generic batch dispatcher compiled to 6,116 bytes with the ASOF body
separate. These symbol sizes are diagnostic only. They cannot identify the
cause of earlier fluctuations. The ordered workload exercises aligned
keys. Other key orders, nullable fallback and split timestamp groups have
correctness coverage only.

## Ordered probe helper

The [helper extraction](plan.md#ordered-probe-complexity-fix) at
`a3bd4e7d29324e8b5fbb3624d5730f81394d6f28` was held. The first interval
round was inconclusive under the paired rule. The second round alone
cannot clear it. All 2,112 calls passed the oracle. These independent
[measurements](helper.jsonl.gz) use the same baseline and units as above.
The release build took 5m09s. Measurement took 220.46 s.

| Case            | p50 ms           | p95 ms           | M rows/s       | Hot peak MiB    | Time delta R1     | Time delta R2     | Verdict      |
|-----------------|------------------|------------------|----------------|-----------------|-------------------|-------------------|--------------|
| ASOF reverse 16 | 108.372 → 78.421 | 114.668 → 87.741 | 9.29 → 12.60   | 340.79 → 294.11 | -29.21 to -18.68% | -30.12 to -21.59% | improved     |
| ASOF reverse 1  | 111.265 → 81.111 | 117.349 → 89.235 | 8.94 → 12.17   | 291.94 → 282.65 | -27.59 to -20.89% | -31.97 to -22.24% | improved     |
| ASOF ordered    | 13.497 → 7.962   | 14.301 → 9.020   | 74.29 → 124.58 | 302.38 → 306.23 | -45.11 to -40.31% | -41.39 to -34.63% | improved     |
| Interval        | 16.304 → 13.737  | 19.245 → 17.397  | 7.84 → 9.22    | 387.05 → 368.93 | -21.35 to 5.82%   | -24.39 to -15.64% | inconclusive |

Ordered peak RSS increased by 3.86 MiB. File-backed RSS at return grew
by 6.17 MiB and anonymous RSS fell by 2.37 MiB. For interval, the first
round includes 12.86 → 13.61 ms in its last pair. Retain all pairs and
do not pool any observations across builds.

## Interval input slices and consecutive matches

The [new comparison](plan.md#interval-input-slices-and-consecutive-matches)
uses main `9c19cdc63872b4a6e59107a4678d79a4825161c7` and candidate
`f3cabd4dbfff4d0597a7fa16cca09ae3f14e0bcf`. The [raw samples](slices.jsonl.gz)
contain both binary hashes, all 2,112 oracle checks, plans and memory readings.
All four workloads improved in both rounds. Timings are block means, with
3, 3, 24 and 18 calls per block respectively. p95 describes the distribution
of those means. Throughput uses input rows on one side. The baseline build
took 10m58s and the candidate build took 3m35s. Measurement took 210.79 s.

| Case            | p50 ms          | p95 ms           | M rows/s       | Hot peak MiB    | Time delta R1     | Time delta R2     | Verdict  |
|-----------------|-----------------|------------------|----------------|-----------------|-------------------|-------------------|----------|
| ASOF reverse 16 | 96.889 → 63.142 | 104.198 → 66.565 | 10.38 → 15.75  | 340.68 → 294.27 | -40.45 to -37.62% | -30.98 to -25.77% | improved |
| ASOF reverse 1  | 95.510 → 68.795 | 103.989 → 78.146 | 10.31 → 14.17  | 291.96 → 282.68 | -29.34 to -25.72% | -30.41 to -22.56% | improved |
| ASOF ordered    | 13.500 → 8.038  | 14.534 → 8.582   | 73.75 → 123.70 | 299.38 → 309.01 | -43.89 to -34.90% | -44.48 to -37.61% | improved |
| Interval        | 16.847 → 9.387  | 19.363 → 11.134  | 7.34 → 13.35   | 382.09 → 367.14 | -46.39 to -38.20% | -50.13 to -41.43% | improved |

The cold peak increments on reverse 16 fell from 97.95 and 97.45 MiB
to 34.20 and 34.13 MiB. Interval fell from 98.79 and 98.81 MiB to 66.75
and 66.65 MiB. Removing the whole left projection keeps the 8,192-row
interval initialization test below 16 KiB of cumulative allocation,
down from 241,290 bytes. A second dense partition with 2,048 offsets
allocates under 4 KiB, down from 16,408 bytes.

**Ordered ASOF hot peak RSS rose by 9.63 MiB.** At return, median
file-backed RSS grew 6.16 MiB and anonymous RSS grew 3.53 MiB. The
anonymous increase varied by round (+4.29 and +0.84 MiB). Cold anonymous
increments fell from 8,076 and 8,056 KiB to 8,000 and 7,936 KiB. Cold
file-backed increments rose from 22,272 to 26,096 KiB in both rounds.
Eliminating the aligned winner map reduces local allocations. This did
not lower total process memory for ordered inputs. These process readings
include retained memory from validation on previous calls.

The benchmarks exercise aligned ordered keys and dense interval matches.
Non-aligned probes, gaps, nulls, ties, uneven slices and overflowing
timestamps have correctness checks only.
