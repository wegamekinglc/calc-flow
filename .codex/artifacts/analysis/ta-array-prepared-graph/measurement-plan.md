# Prepared array graph end-to-end measurement

Compare the installed Python entry point `Program.prepare_arrays(...).run(...)` with the public eager prepared indicators and `calc_flow.array` arithmetic. Both arms use the same optimized native module and run from the same interpreter. Program graph declaration, compilation, indicator preparation, runtime registration and fixture creation are outside the warm latency interval. Import, setup, validation, warmup and reporting count against the 600-second end-to-end measurement budget. Build time is separate.

| Workload                                        | Input boundary                   | Calls per timing sample |
|-------------------------------------------------|----------------------------------|-------------------------|
| BOP, SUPERTREND and CDLENGULFING, 32 rows       | Four existing owners to Arrow    | 512                     |
| BOP, SUPERTREND and CDLENGULFING, 8,192 rows    | Four immutable ndarrays to Arrow | 32                      |
| BOP and eight binary arithmetic steps, 2²⁰ rows | Four existing owners to Arrow    | 1                       |

Use deterministic, finite Float64 OHLC arrays with immutable bytes backing. The indicator graph returns BOP, both SUPERTREND fields and CDLENGULFING. Baseline functions are prepared just once, take the same owners, and release intermediates at the earliest normal point. In the raw-input case both arms strictly borrow each ndarray with `asarray(copy=False)` on each invocation. The large graph computes BOP followed by `+high`, `-low`, `*close`, `/open` twice and returns the last result. Eager explicitly overwrites the predecessor at each step. Time the entire call through publication and destruction of every exposed Arrow result, including normal Python result packaging. Keep the result column order the same.

Before timing, compare values, types, null masks, column order and shapes, assert strict borrowed input addresses, and check previously returned results after rerunning with different input. Compare the arithmetic with a separate NumPy calculation. Retain the input digest and binary checksum. Record exact source tree, Python and dependency versions, host and CPU affinity. Set native and numerical library thread counts to one. Use two rounds of ten adjacent pairs, alternating AB/BA and reversing the initial order in round two. Warm both arms twice before the measured rounds. Report per-arm medians and the maintained `paired_round` intervals through the 5% comparison rule. Keep raw timings and check results, even if inconclusive.

Measure process peak RSS independently for the large workload. Use the same sampling order in isolated Python processes with the fixture, owners and plans already built. Read the pre-call RSS, reset Linux VmHWM via `/proc/self/clear_refs` mode 5, execute the selected public arm, and report the maximum resident set and increase above the pre-call baseline. Use two rounds of ten adjacent process pairs, with the same budget as timing. Report both absolute peaks and paired differences, and include the allocator-level check from the Rust graph tests when available. RSS and participating Rust buffer capacity measure different quantities.

Use one clean committed source tree, one installed ABI3 wheel and one
CPython 3.13 interpreter for all samples. The build uses Rust 1.95,
an optimized release profile, disabled LTO, and 16 codegen units. The
build manifest records the exact source and hashes of the wheel and its
native extension. The runner checks installed files against the wheel
before sampling. Pin the process and its memory workers to one logical CPU,
keep the paired groups sequential, and record the provenance alongside the
observations.
