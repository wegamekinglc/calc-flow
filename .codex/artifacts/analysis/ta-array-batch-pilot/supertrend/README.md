# Supertrend batch evidence

The release source is `3984e289`, stacked on the initial TA batch pilot and
the Int32 owner work. The prepared and eager Python APIs accept HLC columns
and return Float64 band values and Int32 direction. They share one
validity bitmap, admit only aligned finite native vectors, and use the
same bounded upstream kernel.

An independent period-two fixture covers two direction reversals. Its
Float64 band and signed integer expectations also match the official C
typed call. On the 1,024-row shared catalog fixture, the release wheel
matched the official C library bit for bit across 6,078 applicable output
cells for the three parameter sets. The checks included borrowed input
value addresses, warmup length, and shared output bitmap addresses. They
also checked every sampled trend was either −1 or +1.

At 1,024 rows the charged output footprint is 12,432 bytes, including
12,288 value bytes, 128 shared bitmap bytes and 16 shape bytes. The release
Rust probe admits this exact budget and rejects 12,431 bytes. The allocator
observes 10 application-level allocations and a 12,824-byte additional
single-thread heap peak, including fixed ownership overhead. Direct calls
into official Rust TA-Lib with preallocated outputs observed zero
allocations for all three parameter cases. The code carries ATR, both
bands and trend in scalar variables and bounds the non-interruptible call
at 10 million rows. No elapsed-time measurements were taken.

- [C ABI differential inputs, outputs and checksums](c-differential.json)
- [C ABI differential driver](check-c.py)
- [Upstream allocation observations](allocations.tsv)
- [Upstream allocation probe](kernel-allocations.rs)
- [Release batch allocation observations](batch-allocations.log)
- [Release batch allocation probe](batch-allocations.rs)
- [Worktree compile/link helper](link-batch.sh)

The CPython 3.9 ABI3 wheel has SHA-256
`657c969cdb67bc72fb96e65c54701ef5d16474db25d0425706a92c2a3bfb9c92`.
Using the package from this wheel, the Supertrend, existing batch TA, and
Int32 suites passed 13 tests on each of CPython 3.13 and CPython 3.9.
Scoped core test-mode and binding Clippy passed with workspace lint
settings.

An isolated CPython 3.9 install with NumPy 1.26.4 and PyArrow 12.0.1 also
passed the same 13 cases. [Installed-wheel test result](pytest39-installed.log)

To rerun the C differential, pass the `target/ta-lib-array-research` directory
from the TA-Lib catalog study as the sole argument to `check-c.py`. Use the
matching installed package. The batch allocation script accepts the release
directory, the measured `calc_flow` rlib, the `allocation_counter` rlib, and the
catalog input directory, in that order.
