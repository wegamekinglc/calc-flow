# TA-Lib BOP, SMA and Bollinger Bands

The public finite-array entry points use the official TA-Lib 0.8.4 Rust crate.
BOP and SMA return one Float64 owner. BBANDS returns three named Float64 owners
and uses the SMA middle band. Prepared calls retain the checked parameter
values, lookback, and execution limits. TA-Lib also applies its own native
call guards.

The Rust adapter borrows F64 slices, fills aligned result tails in place, and
allocates one packed bitmap for the warmup prefix. Each result budget includes
8 bytes per element, one shape entry, and its share of the single bitmap.
BOP and SMA have no heap scratch in the pinned typed implementation. BBANDS
uses its writable output buffers for the SMA middle-band and standard-deviation
calculations on the supported SMA branch. The other MA branches use separately
allocated temporaries and require their own bounds before admission.
[TA-Lib BOP](https://github.com/TA-Lib/ta-lib/blob/v0.8.4/ta_codegen/output/rust/library/src/ta_func/bop.rs) ·
[SMA](https://github.com/TA-Lib/ta-lib/blob/v0.8.4/ta_codegen/output/rust/library/src/ta_func/sma.rs) ·
[BBANDS scratch branches](https://github.com/TA-Lib/ta-lib/blob/v0.8.4/ta_codegen/output/rust/library/src/ta_func/bbands.rs#L246-L493)

The automated Python and Rust tests cover independent numeric cases, bad rows,
bounds, zero/short arrays, valid prefix ranges, bitmap identity and the exact
allocation-budget boundary. The optional golden probe takes the generated
compact buffers from the catalog differential in the TA-Lib evaluation.
For each function it checks both public call modes, and compares warmup
validity and output bytes.

## Measured results

One Linux WSL2 machine, i9-13900HX, CPU 6. Both arms ran in the same installed
release layout. Each range below comes from one of the two predeclared timing
rounds. The comparison includes output construction and destruction.

| Case       | Baseline median, µs | Prepared median, µs | Paired change           |
|------------|---------------------|---------------------|-------------------------|
| BOP 8,192  | 250.21 / 246.14     | 14.52 / 14.75       | −94.30% / −94.21%        |
| SMA 8,192  | 118.55 / 125.26     | 12.35 / 12.95       | −89.46% / −89.65%        |

For BOP, the two intervals are [−94.63%, −93.91%] and [−94.38%, −93.87%].
The arithmetic and select baseline materializes five arrays with a combined
263,208 retained bytes, including shape entries. The prepared kernel holds
the 65,544-byte result allocation. This accounts for those array buffers.
It excludes fixed headers, allocator overhead, and process-wide memory.

The SMA case compares the existing compensated rolling mean with TA-Lib SMA.
Their outputs match bitwise on the registered price sequence and can differ
for other inputs. Both public modes produced 5,034 bitwise-equal compact
values in the 1,024-row C/Rust golden dataset. The release extension ran all
26 focused array-interop and TA tests under CPython 3.13 and 3.9.
The source recorded in the timing JSON precedes the subsequent lint edits
to input validation, result construction and registration. The same buffer
layouts and numerical kernels are used.
[Raw paired timings and extension digest](results.json) · [Golden verification](golden.json)

## Integer indices and pattern scores

MINMAXINDEX and CDLENGULFING add three native Int32 columns. The same 1,024-row
C/Rust reference verified 3,012 compact values in each public call mode. The
independent tests check latest ties in a sliced input, signed candle scores,
null prefixes, and zero-copy Int32 interchange to Arrow, Batch and NumPy.
The combined 35-test suite passed on CPython 3.13.9 with NumPy 2.5.1 and
PyArrow 24.0.0, and on CPython 3.9.25 with NumPy 1.26.4 and PyArrow 12.0.1.
The benchmark above covers BOP and SMA. [Integer verification](integer-golden.json)

The independently built Supertrend wheel matched the C reference across
6,078 compact outputs and three parameter sets. At 1,024 rows, the output
budget is 12,432 bytes and the requested additional application heap peaked
at 12,824 bytes. The upstream call, with outputs already provided, made zero
heap allocations in the probe. This evidence identifies the independent
Supertrend source and wheel digest. [Supertrend references and allocation probes](supertrend/README.md)

## Combined release validation

The integrated abi3 package passed 38 focused tests on each of CPython 3.13
and 3.9. On the 1,024-row fixture, six direct and six prepared calls produced
10 result columns per mode. Each mode matched 10,074 compact values bitwise
and preserved 166 warmup nulls. The Supertrend ABI differential at three
parameter sets also reproduced its independently recorded JSON byte for byte.
[Combined release verification and extension digest](combined-golden.json)

## Reproduction

Build a release Python package from the checkout and set `PYTHONPATH` to the
installed or isolated package and the repository root. Do not place a native
extension in the source package. Then run these commands from the repository
root with a Python environment containing PyArrow and NumPy.

```bash
artifact=.codex/artifacts/analysis/ta-array-batch-pilot
python -m pytest python/tests/test_native_array_ta.py -q
python "$artifact/verify_golden.py" /path/to/ta-lib-array-research/catalog
python "$artifact/verify_golden.py" /path/to/ta-lib-array-research/catalog \
  --names MINMAXINDEX CDLENGULFING SUPERTREND
timeout 240s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python "$artifact/measure.py" > target/ta-batch-pilot-timings.json
```

The Linux performance runner pins logical CPU 6. The paired measurement
compares operation chains with the prepared indicators on the same owner and
dense fixture. It includes result construction and release, with oracle
calculations outside the timer. [Prespecified workload and statistics](protocol.md)
