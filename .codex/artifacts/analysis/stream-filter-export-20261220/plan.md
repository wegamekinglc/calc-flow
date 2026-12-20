# Stream filter selection and export plan

Record before sampling on 2026-12-20. A is main at
`d5c15a53882d94cb44145d17706faa2c178ca075`. The staged B first tests
decoding scattered selections four rows at a time. The binding change
will transfer table chunks to a C stream lazily and read the row count
without cloning the envelope. Keep the grouped selection only if the
isolated measurement supports it. Do not extend the sample count.

## Cases and decision

1. Measure one shuffled 250,048-row worker block with 62,512 hits on the
   two 64-bit columns for the same masked equality. Use the prior isolated
   Rust driver with two fresh processes, one warmup then 50 pairs per
   round in alternating order, reversed in round two. A and B share
   input, have independent job caches and validate every output with Arrow.
   Compare times using the standard paired rule. Process RSS cannot be
   split between the two sides. Retain the change for an improved verdict
   and remove it otherwise.
2. Feed a running job 1M-row shuffled inputs. Measure processing through
   receipt, entry to the sink and Arrow export. This is the end-to-end
   check for the scattered mask and four-chunk output.
3. Use a running job with a 1M-row price comparison as a second source
   of scattered masks independent of the modulo rule.
4. Run the ten-message 10M-row ordered stream to check delivery with the
   unchanged strided kernel and retained outputs. Record startup,
   first result and complete call as well as ready-to-Arrow time.
5. Run Polars streaming collection and conversion on 10M rows as the
   external reference. Report the adapter boundary separately.

Use the [previous paired comparison](../stream-filter-delivery-20261220/compare.py)
with the ordered repeated case omitted. Two fresh rounds with one warmup
then 50 measured messages per side per running job, 10 measurements per
side for complete jobs and 10 for Polars per round. Alternate AB/BA,
reversing case and process order in round two. Check build identity, input
sharing, exact ordered output and chunk counts. Record process peak RSS,
anonymous RSS after release, pooled median, p95 and paired intervals.
Use the repository's 5% verdict. Treat p95 and RSS in a reused process
as descriptive.

## Resources

Allow 60 seconds for the isolated test and 480 seconds for the paired run
including fixture creation, validation, warmup, statistics and cleanup.
Use CPUs 20,22,24,26 with four runtime and Polars workers and one BLAS
thread. Pin the isolated test to CPU 20. Stop for load5 at least 32,
less than 4 GiB available, process peak RSS over 24 GiB, incorrect output
or timeout. Build time is separate. Reuse the prior B binary for A with
identical sources. Estimate 5–30 seconds for the isolated release driver
and 4–12 minutes for the binding build. Keep portable Rust 1.95.0 with
the same release settings as the previous study.

## Gate and build record

The new scattered copy test initially failed to build with E0425.
The existing export implementation requested two envelope clones to
read the row count and export four chunks. Opening the old reader
increased the reference count on the test column from six to ten.
Table handoff and Python root lookup allocated four times on the Rust
calling thread. The new tests require zero, six and zero respectively.

The isolated driver took 4.04 s to build and 0.49 s to run with both
rounds, validation and statistics. The group's paired intervals met
the improvement rule, so the integrated candidate is
`4a137cc3e331645146baed46d1e934aeafe940be`. Its selection source is
identical to the isolated candidate at `cd40de48`.

The prebuilt A library comes from `0a0c7632` in the preceding comparison.
The code and build inputs at A match that revision. Only the analysis
artifacts and merge commit differ.

The B release build took 4m14s. The expected SHA-256 digests are
`bde2f57c5eceb8bf69f2ccb0762c8c765505665be6fcb80e719397f7c40bd786` for A
and `e43966dab077c60415fb827bc90ad3464c7c362ac1366e9878be32e4f5e2fbf8` for B.

## Regression diagnosis

The first integrated comparison took 33.06 seconds. It stopped the
prototype from shipping. The 1M shuffled median increased by 20.1%.
Both round intervals exceeded +5%. The time up to sink entry also
regressed, while the Arrow conversion comparison was inconclusive.
In the portable release library each group called two out-of-line
`array::try_map` helpers, each with four more calls for element access.
Those calls were absent in the standalone build.

Change the group implementation to use the four positions directly
and check the resulting release library for the two calls. Use A
unchanged against this distinct implementation C on the same four
integrated workloads with the same sample counts and rules. Reserve
400 seconds including startup, fixture creation, validation, statistics
and cleanup. The completed measurements used less than 35 seconds.
Allow 4–12 minutes separately for the new build. No new isolated trials
or extra samples on B. Keep all B data and reject any confirmed
regression in C. Do not pool the two comparisons.

C is `66558d45f1d60b84f0c22ce312b2cf3cd47cf688`. Its release build
took 4m08s. Expected library SHA-256 before sampling is
`ec677af8c0c84d0431d26c017ac2bfa7382f6bed854993b1a884ed9fa1e794bc`.
