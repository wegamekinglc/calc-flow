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

## Reproduction

Build a release Python package from the checkout and set `PYTHONPATH` to the
installed or isolated package and the repository root. Do not place a native
extension in the source package. Then run these commands from the repository
root with a Python environment containing PyArrow and NumPy.

```bash
artifact=.codex/artifacts/analysis/ta-array-batch-pilot
python -m pytest python/tests/test_native_array_ta.py -q
python "$artifact/verify_golden.py" /path/to/ta-lib-array-research/catalog
timeout 240s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python "$artifact/measure.py" > target/ta-batch-pilot-timings.json
```

The Linux performance runner pins logical CPU 6. The paired measurement
compares operation chains with the prepared indicators on the same owner and
dense fixture. It includes result construction and release, with oracle
calculations outside the timer. [Prespecified workload and statistics](protocol.md)
