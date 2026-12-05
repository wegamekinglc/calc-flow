# MAVP and STOCHRSI verification

The finite-array adapters call the typed Rust TA-Lib 0.8.4 SMA branches.
The [Python tests](../../../../python/tests/test_native_array_ta_adaptive.py)
generate the same deterministic 1,024 prices and periods as the C and Rust
catalog fixture, then compare the little-endian result bytes to three known
SHA-256 digests. Additional hand-calculated cases exercise clamping and
truncation, short input, unit windows, smoothing, and shared validity.

The [kernel allocation tests](../../../../crates/calc-flow/src/array/ta/adaptive_allocation_tests.rs)
prepare all arguments and output buffers before counting thread-local
allocations during each TA-Lib call. They check both cumulative requests and
maximum simultaneously live payload bytes for nine input and option
combinations. The [adapter rejection test](../../../../crates/calc-flow/src/array/ta/tests.rs)
checks that a budget one byte below the required total fails before any
row-sized allocation. See the [budget formulas](../../../../docs/python-api.md#mavp-and-stochrsi)
and [release-build verification](verification.json).

The Rust checks run from a source checkout. The Python tests require a Python
environment containing the extension built from the same revision, NumPy,
PyArrow, and pytest.

```sh
cargo test --locked -p calc-flow --lib array::ta::adaptive_allocation_tests
cargo test --locked -p calc-flow --lib adaptive_byte_rejection_precedes_row_sized_allocations
python -m pytest -q python/tests/test_native_array_ta.py python/tests/test_native_array_ta_adaptive.py
```
