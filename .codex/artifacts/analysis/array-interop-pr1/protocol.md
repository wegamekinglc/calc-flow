# Array interop paired measurement

Compare clean release builds of main and the interop branch in the same
source directory with the lockfile, Rust toolchain, features and release
profile held constant. Save each extension under its own Python import
root. Use the same Python, NumPy and PyArrow, pin both workers to one
logical CPU and fix the BLAS thread counts at one. Build time is separate.

| Case                       | Rows    | Calls per observation | Baseline                        | Candidate                                  |
|----------------------------|---------|-----------------------|---------------------------------|--------------------------------------------|
| Small f64 roundtrip        | 32      | 1,024                 | NumPy snapshot in and out       | Strict NumPy borrow in and out             |
| Snapshot control           | 32      | 1,024                 | NumPy snapshot in and out       | Same default snapshot in and out           |
| Large f64 roundtrip        | 262,144 | 16                    | NumPy snapshot in and out       | Strict NumPy borrow in and out             |
| Nullable sliced f64 export | 262,144 | 64                    | Arrow input, reshape and export | Same public calls after bitmap owner fix   |

The snapshot control checks existing callers that leave the copy defaults
unchanged. The other three workloads exercise the new borrowing paths or the
Arrow bitmap fix. Precreate and validate one fixture per worker. NumPy uses aligned, immutable bytes-backed
F64, and the Arrow case uses a non-byte-aligned slice offset of 11 with
alternating null and valid slots. The Arrow case includes import, reshape
and export but excludes fixture creation. Compare payload equality
outside timing, NumPy with exact pointer and shape checks, Arrow with
logical values and independent mask/value addresses and offsets. Use code
paths plus address observations to report payload materializations and
their logical bytes. Python-level peak memory and process RSS are outside
this protocol.

Time complete calls including output destruction. Warm once per arm and
then run two rounds, ten paired observations per case per round. Alternate
AB/BA and reverse the order in the second round. Exchange commands with
persistent subprocesses outside the interval. Retain the per-observation
time per call and use the repository paired interval. Record exact builds
and host provenance. Keep the whole measurement within 180 seconds,
including startup, fixtures, validation and cleanup. Do not add runs
based on the observed speedup. When both paired interval lower bounds
exceed +5%, report that workload as slower under the repository rule.
