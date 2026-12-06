# Prepared TA-Lib pilot measurement

All arms use the same installed candidate release package, pinned TA-Lib 0.8.4,
and borrowed Float64 inputs created before timing. Measure one thread on Linux
logical CPU 6. Record the loaded extension, its hash, CPU and Python. Set native
math library thread counts to one. Each case has two rounds of ten pairs, five
untimed warmups per arm and fixed repetitions. Alternate AB/BA, reversing the
starting order in round two. Timing includes result construction and dropping
but excludes input binding, preparation of the prepared call, and validation
of results against the reference. Preflight and measurement together have a
four-minute cap. The release build and test invocation run separately.

| Case                           | Baseline                               | Candidate    | Repetitions |
|--------------------------------|----------------------------------------|--------------|-------------|
| BOP, 8192 rows, four owners     | Native arithmetic and where           | Prepared BOP | 96          |
| SMA20, 8192 rows, one owner     | Existing rolling_mean, min_periods=20 | Prepared SMA | 96          |

For BOP the baseline computes high−low and close−open, divides the two
columns, compares the spread against a prepared zero scalar, and selects
zero for a nonpositive spread with where. Inputs have exact dyadic prices
and stable positive or zero spreads. Require exactly equal results and a
matching independent formula. Report the retained byte counters of each
materialized arithmetic intermediate and result outside timing. The counters
include array shape storage and exclude fixed wrapping overhead and RSS.
For SMA require exact values and validity including 19 warmup nulls. The
existing recurrence and TA-Lib SMA may differ on other inputs.

Use the repository's `paired_round` to summarize each round and preserve raw
per-pair samples. The follow-up functional gate compares BOP, SMA and BBANDS
with pinned C and Rust golden outputs from the broader TA-Lib study. That
comparison is outside the timed experiment.
