# Prototype B and the integrated regression

A is `d5c15a53`. B is `4a137cc3`. The [measurement plan](../plan.md)
specifies the cases and decision rule. These are the original numbers
before changing the grouped loads. The A processes in this run are
independent of those in the [final comparison](../README.md).
Keep the comparisons separate.

## Processing time and throughput

| Filter      | Side | p50 ms | p95 ms | M rows/s | Rows out  | Chunks |
|-------------|------|--------|--------|----------|-----------|--------|
| 10M stream  | A    | 9.197  | 10.266 | 1087.4   | 2,500,000 | 40     |
| 10M stream  | B    | 9.291  | 11.338 | 1076.3   | 2,500,000 | 40     |
| 10M Polars  | Ref  | 8.015  | 8.545  | 1247.6   | 2,500,000 | 255    |
| 1M shuffled | A    | 1.179  | 1.514  | 847.9    | 250,000   | 4      |
| 1M shuffled | B    | 1.417  | 1.928  | 705.9    | 250,000   | 4      |
| 1M price    | A    | 1.428  | 1.847  | 700.4    | 250,982   | 4      |
| 1M price    | B    | 1.459  | 1.879  | 685.2    | 250,982   | 4      |

The 1M shuffled case regressed 20.1% at the median. Time to enter the
Python sink went from 1.063 to 1.328 ms. Paired intervals for that
component were [+11.2%, +44.9%] and [+11.8%, +40.2%]. Median export
time moved less than 1 µs. Both shuffled and price export comparisons
were inconclusive.

| Filter      | Side | To sink µs | Export µs | Sink to caller µs |
|-------------|------|------------|-----------|-------------------|
| 1M shuffled | A    | 1063.03    | 56.52     | 102.29            |
| 1M shuffled | B    | 1328.38    | 57.00     | 103.41            |
| 1M price    | A    | 1341.79    | 49.05     | 92.50             |
| 1M price    | B    | 1373.81    | 50.07     | 93.49             |

## Startup and first delivery

Medians and full-call p95 in milliseconds follow the same timing
boundaries as the final comparison.

| Side | Start  | First  | Ready to first | Complete p50 | Complete p95 |
|------|--------|--------|----------------|--------------|--------------|
| A    | 21.091 | 23.193 | 2.244          | 42.348       | 45.918       |
| B    | 20.283 | 22.925 | 2.397          | 41.109       | 45.440       |

## Process RSS

All values are MiB. The median before the call, the process high-water
mark during the call and the median after release include the input,
resident code and effects of previous calls.

| Filter      | Side | Before | Peak p50 | Peak p95 | Max peak | Released | Anon released |
|-------------|------|--------|----------|----------|----------|----------|---------------|
| 10M stream  | A    | 724.07 | 726.04   | 745.96   | 745.97   | 726.04   | 596.79        |
| 10M stream  | B    | 736.16 | 739.95   | 757.64   | 761.28   | 739.95   | 602.51        |
| 10M Polars  | Ref  | 819.34 | 820.12   | 826.19   | 883.92   | 819.34   | 732.45        |
| 1M shuffled | A    | 234.83 | 234.83   | 234.85   | 234.85   | 234.83   | 105.26        |
| 1M shuffled | B    | 242.64 | 242.65   | 242.78   | 242.78   | 242.65   | 105.75        |
| 1M price    | A    | 235.85 | 235.86   | 235.87   | 235.88   | 235.86   | 112.29        |
| 1M price    | B    | 243.25 | 243.25   | 243.29   | 243.29   | 243.25   | 112.82        |

## Paired changes

| Filter          | Metric | p50 change | Round 1 %      | Round 2 %      | Verdict                 |
|-----------------|--------|------------|----------------|----------------|-------------------------|
| 10M stream      | ms     | +1.0%      | [-11.6, +3.9]  | [-10.0, +14.8] | inconclusive            |
| 10M stream      | MiB    | +1.9%      | [+1.2, +2.2]   | [+0.0, +2.1]   | no-confirmed-regression |
| 10M start       | ms     | -3.8%      | [-24.6, +10.9] | [-19.0, +12.2] | inconclusive            |
| 10M first       | ms     | -1.2%      | [-22.7, +8.8]  | [-17.4, +13.4] | inconclusive            |
| 10M ready_first | ms     | +6.8%      | [-6.5, +36.7]  | [-7.7, +33.3]  | inconclusive            |
| 10M call        | ms     | -2.9%      | [-11.1, +7.9]  | [-14.4, +6.8]  | inconclusive            |
| 1M shuffled     | ms     | +20.1%     | [+9.4, +41.2]  | [+8.3, +37.3]  | regression              |
| 1M shuffled     | MiB    | +3.3%      | [+3.4, +3.4]   | [+3.3, +3.3]   | no-confirmed-regression |
| 1M price        | ms     | +2.2%      | [-12.5, +17.6] | [-10.1, +19.4] | inconclusive            |
| 1M price        | MiB    | +3.1%      | [+3.1, +3.1]   | [+3.1, +3.1]   | no-confirmed-regression |

The integrated run included 460 measured outputs plus 14 warmups, all
checked for ordered values. At least 27.48 GiB of memory was available at
recorded sample boundaries. See the [raw observations](samples.jsonl.gz)
and [summary](stats.json).
