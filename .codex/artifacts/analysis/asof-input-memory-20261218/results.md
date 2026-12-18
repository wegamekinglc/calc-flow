# Batch Join results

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
