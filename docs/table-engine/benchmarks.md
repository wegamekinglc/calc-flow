# Table engine benchmarks

[Table engine](README.md)

The cases below measure distinct boundaries, from a complete Python stream
job to a Rust operator delivering output over a bounded edge. The
[shared benchmark suite](../benchmark-suite.md) defines provenance,
the comparison rule and scheduled workloads. For specific workloads,
see [SQL performance](sql-datafusion-performance.md) and
[warm streaming performance](warm-stream-performance.md).

## Streaming operator examples

`benchmarks/test_stream_operators.py` exercises Expression, SQL, Rolling,
CrossSection, WindowAggregate, StreamJoin, and StreamAsofJoin through fresh
owned `Program.stream` jobs. Rolling has one incremental-state case and two
scan cases with 64- and 256-row frames; each scan case requests argmax,
argmin, rank, quantile, distinct count, and linear decay. CrossSection
requests mean, residual, and top/bottom quantile masks. The Rust `stream_union` Criterion
target measures native two-input forwarding. Python supports
[`union_all`](relational-frontends.md) in both batch and stream mode.

The Python timing scope includes compilation, runner startup, prepared Arrow
batch delivery, watermarks, output conversion, and job completion. Input
construction, batch splitting, and output validation occur outside the timed
call. Each case uses 16 entities and 640-row batches, with 10-tick aggregate
windows. The input cap is 20,000 rows, giving 960, 9,920, and 20,000 rows at
the overhead, small, and standard scales. Join and ASOF receive the same
prepared table on two distinct bindings. The Python Join and ASOF cases cap
each input at 3,200 and 1,920 rows; the engine matrix and dedicated Rust
targets measure larger join workloads. The jobs use the convenience defaults:
checkpointing off and generated watermarks after every advancing batch. These
measurements are informational and have a different scope from the
ready-runner engine matrix.

`benchmarks/test_program_engine.py` adds four separately identified cases:
SQL and streaming `Program.execute` over the same projection or cumulative
aggregate declaration. The timer starts after engine selection and input
construction and ends at Arrow output. Streaming includes its owned job and
returns one full aggregate snapshot per 640-row batch and runs with the
convenience defaults, without checkpoints. Inputs cap at 20,000
rows. Existing compiled-plan and direct `Program.stream` case identities and
timing boundaries remain unchanged.

## Single-batch cross-section order

The scheduled `cross-section-order` shard runs two exact-time mean cases,
`canonical` and `disordered`. Both use a single 1,280,000-row Arrow record
batch with 64 symbols at each of 20,000 increasing timestamps. The canonical
input is ordered by `(event_time, symbol, sequence)`. The disordered input
exchanges `S000` and `S001` within each timestamp while keeping timestamps,
sequence values and prices in place. Each sample delivers one source data
event through an owned `Program.stream` job with checkpointing disabled.

The execution timer starts with the Arrow input prepared. It includes
planning, job startup, output materialization and job closure. Each sample
runs in a fresh Linux worker. After preparing the input, the worker resets
`VmHWM` and records the starting RSS. The peak RSS covers execution through
the completed Arrow output. The worker checks the output schema and all
rows in canonical order. An independent mean oracle checks every value with
an absolute tolerance of `1e-10`. The SHA-256 of the actual output arrays
must match across both wheels and both rounds.
Fixture setup and oracle validation occur outside the timing and peak window.
Execution RSS growth is peak RSS minus starting RSS.

Both sealed wheels use the candidate's harness. Time and peak RSS each use
the [two-round paired regression rule](../benchmark-suite.md#revision-comparisons-and-regression-gate)
with ten alternating pairs per round and a +5% threshold. Every candidate
sample must also keep execution RSS growth at or below 256 MiB. The shard
reuses the `rust-baseline` wheel built from the head's first parent, or from an
explicit baseline SHA when supplied. To recover this shard with
`suite-recovery`, supply the source run's baseline SHA for this shard.

## ASOF settlement measurements

The ASOF settlement and Join materialization targets require
`benchmark-internals` to set their explicit 10,000-row, 64 MiB fixture budgets.
Comparisons use matching build and workload fingerprints or a reviewed
cross-dependency declaration with exact endpoints.

`stream_asof_perf` is an independent Rust target for bounded backward ASOF.
It measures `operator-watermark-settlement`: one large watermark advance
settles preloaded pending left rows against retained right history. Input
construction/admission, optional operator snapshot restoration, checkpoint
capture, and the full row oracle remain outside performance samples.
The restored workload uses an in-memory operator snapshot; it does not measure
managed checkpoint publication, source replay, or job restart.

The target and `scripts/benchmark_suite/asof.py` share this exact inventory.
`pending` counts left rows to finalize; `retained` counts right payload rows,
not total charged state. Total state also includes pending left and any
identity-only entries. Every workload retains its right rows after settlement.

| Case                 | Pending left | Retained right | Keys               | Restored |
|----------------------|--------------|----------------|--------------------|----------|
| `balanced_512`       | 512          | 512            | 32, balanced       | No       |
| `balanced_2048`      | 2,048        | 2,048          | 32, balanced       | No       |
| `balanced_8192`      | 8,192        | 8,192          | 32, balanced       | No       |
| `fixed128_right512`  | 128          | 512            | 32, balanced       | No       |
| `fixed128_right2048` | 128          | 2,048          | 32, balanced       | No       |
| `fixed128_right8192` | 128          | 8,192          | 32, balanced       | No       |
| `skew_8192`          | 8,192        | 8,192          | About 90% on key 0 | No       |
| `restored_skew_8192` | 8,192        | 8,192          | About 90% on key 0 | Yes      |

Output chunks adapt to the fixture's explicit 10,000-row, 64 MiB edge budget
and available workspace. The oracle requires positive, bounded chunk sizes
covering every pending row. Left time
starts at 1,000,000 microseconds, right time is 999,999, both watermarks advance
to 2,000,000, and tolerance is 10,000,000 microseconds. The state limits are
100,000 rows and 512 MiB. These choices exercise stable right history; they do
not cover eviction-heavy settlement or imply that arbitrary payloads fit the
same chunk size. See [ASOF state and workspace](asof-join-guide.md#bounded-state-and-workspace).

Run from the repository root:

```bash
cargo bench --locked -p calc-flow --features benchmark-internals --bench stream_asof_perf -- --output target/asof.json
cargo bench --locked -p calc-flow --features benchmark-internals --bench stream_asof_perf -- --check --output target/asof-check.json
```

Normal mode runs the strict-frontier/cancellation/restore check, then one full
row oracle and 20 samples for each of the eight cases. `--check` and `--test`
run the same correctness checks with empty `samples` arrays; their oracle
diagnostics are not timing evidence. `--output` writes JSON and creates parent
directories; without it the report is printed to stdout.
The untimed cancellation check seeds 300 more left rows than the default
output row budget, accepts one prefix, cancels the next emission, and restores
the remaining rows without gaps or duplicates.

The report schema is `calc-flow.asof-finalization.v1`. Raw observations retain
elapsed seconds, output rows, chunk row counts and cumulative emission times,
maximum logical chunk bytes, before/after status and checkpoint sizes, and
untimed admission/restore/capture durations. New observations split
`admission_seconds_untimed` into four diagnostics:
`right_fixture_seconds_untimed`, `right_admission_seconds_untimed`,
`left_fixture_seconds_untimed`, and `left_admission_seconds_untimed`. These
measure fixture construction and awaited admission in their existing order;
the original admission total still covers the entire seed, and the primary
watermark timer is unchanged. Historical observations may omit all four.
If any is present, all four must be finite, nonnegative numbers, and their
finite sum must not exceed the admission total, allowing eight ULPs for
floating-point rounding. These diagnostics do not establish optimization gains.
Allocation totals and peaks count
only the measured thread; they exclude allocations on spawned output workers.
Process RSS is sampled separately at 1 ms intervals
through Linux `/proc` and may miss shorter peaks; `rss_available=false`
means RSS is unavailable, not zero memory use.

The Rust adapter saves each block's `stream_asof_perf/asof.json`. Its loader
requires all eight unique cases, exact configurations, successful full-row
oracles, at least 20 samples per case, valid times/counts, bounded chunk
coverage, and the expected final status. It retains all diagnostic observations
in normalized metadata. Oracle-only reports intentionally fail this sampling
contract.

Standalone samples and the Rust shard's ABBA blocks do not constitute a
two-revision paired result. A target absent from the baseline is candidate-only
`new-coverage`; removing a baseline target fails. An ASOF optimization claim
requires separate comparable builds and per-case interleaved observations under
the [paired comparison contract](../benchmark-suite.md#revision-comparisons-and-regression-gate).
Keep product refs, benchmark source, compiled dependencies, binary hashes,
machine identity, and any separately sourced comparison harness with that
evidence. Do not transfer a measured verdict to a later source or build.

`stream_asof_e2e` measures `operator-admission-settlement` separately from the
settlement-only target. Each case admits 100,000 rows per side with 64 keys,
settles the output, and validates every matched row outside timing. The four
cases are `admit_settle_100k` (64,000-row batches), `eviction_ticks` (1,024-row
batches with a watermark after each), `out_of_order_within_watermark` (reversed
rows within each admitted batch), and `composite_key` (two key columns). It
reports elapsed seconds and measured-thread allocation totals, peaks, and
counts for each invocation. The allocation counters exclude output work on
`spawn_blocking` threads, so they are not whole-operator memory figures. The
timing boundary includes that output work but excludes source, sink, checkpoint
publication, and Python adapter time.

```bash
cargo bench --locked -p calc-flow --bench stream_asof_e2e -- --output ../../target/asof-e2e.json
cargo bench --locked -p calc-flow --bench stream_asof_e2e -- --check --output ../../target/asof-e2e-check.json
```

Normal mode records one correctness oracle and 20 samples per case. Check mode
records only the oracle. The Rust benchmark adapter requires all four cases and
retains each timing and allocation observation under the
`calc-flow.asof-e2e.v1` report contract.

## Join materialization measurements

`stream_join_materialization` is an independent Rust benchmark target.
Its `operator-bounded-edge` scope includes the incoming batch's
`process_data`, output materialization, a real bounded edge, and a draining
sink. The slow sink waits after each received chunk, including the final one.
Input construction, left-state preload, runtime startup and full row-oracle
validation are outside performance samples. This is an operator/edge boundary,
not end-to-end managed-job startup or checkpoint recovery.

All four maintained cases use 10 keys and 1,000 incoming right rows. The
preloaded left side has `10 * fan` rows; each incoming row matches `fan`
left rows. Payload width applies to each side's UTF-8 payload. The fixture's
explicit edge budget is 10,000 rows and 64 MiB of logical bytes, independently
of runtime defaults.

| Case               | Payload per side | Fan-out | Sink delay per chunk | Output rows | Output chunks |
|--------------------|------------------|---------|----------------------|-------------|---------------|
| `narrow_f100_fast` | 128 B            | 100     | 0 ms                 | 100,000     | 10            |
| `wide_f10_fast`    | 1 KiB            | 10      | 0 ms                 | 10,000      | 1             |
| `wide_f100_fast`   | 1 KiB            | 100     | 0 ms                 | 100,000     | 10            |
| `wide_f100_slow`   | 1 KiB            | 100     | 10 ms                | 100,000     | 10            |

Run from the repository root:

```bash
cargo bench --locked -p calc-flow --features benchmark-internals --bench stream_join_materialization -- --check
cargo bench --locked -p calc-flow --features benchmark-internals --bench stream_join_materialization -- --output target/join-materialization.json
```

Normal standalone mode runs the pre-cancelled-input check, then one full row
oracle and 20 samples per case. `--check` and `--test` run correctness checks
with empty `samples` arrays: oracle diagnostics are not performance evidence.
`--output` writes JSON and creates parent directories; otherwise the report
goes to stdout. These default samples are independent collection, not an
interleaved comparison between versions.

The `calc-flow.join-materialization.v1` report retains sample times, input
and output rows, chunk counts, maximum logical chunk bytes, queue high-water
bytes, blocked sends and blocked duration. Allocation totals, counts and
active peaks cover the measured execution thread. Process RSS is separate:
Linux `/proc` sampling runs about every 1 ms and includes a first-emit
observation. It can miss shorter peaks; `rss_available=false` means the
measurement is unavailable. A 64 MiB logical edge budget does not cap total
RSS or sink-held output. The [Join memory boundary](streaming-guide.md#join-output-materialization-and-recovery)
also includes retained state, match descriptors, equality-probe scratch and
nested/dictionary preflight costs; these four flat-payload cases do not
establish performance for all payload types.

The Rust adapter saves each block's
`stream_join_materialization/materialization.json`.
`scripts/benchmark_suite/join_materialization.py` requires a nonempty inventory
with unique names, a successful full-row oracle with the configured output
count, at least 20 samples per case, positive finite sample times, and valid
allocation/RSS/queue/backpressure diagnostics. Configured `incoming` and `fan`
values must be positive integers; oracle and sample output-row counts must be
integers matching their product. Boolean and floating-point row counts are
rejected. It retains the configuration, oracle and all raw observations in
normalized metadata. Oracle-only reports do not satisfy this sampling contract.

The Rust shard measures a target absent from the baseline as candidate-only
`new-coverage`; removing a baseline target fails, and removing a case needs a
declaration in `benchmarks/rust-workload-migrations.json`. Whole-suite ABBA
deltas remain informational. A separate version comparison must retain compatible
machine/dependency/workload identities, actual product refs, benchmark source,
sealed binaries and the comparison harness, using the existing
[two-round paired contract](../benchmark-suite.md#revision-comparisons-and-regression-gate).
Neither candidate-only samples nor oracle checks supply a paired verdict, and
a later head does not inherit measurements from an earlier build.
