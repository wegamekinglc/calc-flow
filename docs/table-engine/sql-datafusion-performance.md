# SQL and DataFusion performance controls

[Documentation](../README.md) / 5.3 SQL performance

Calc Flow executes table expressions and SQL with Apache DataFusion 56. The
default configuration uses one fixed partition. Applications can opt into
conservative auto parallelism and independently control native SQL rewrites
and diagnostic collection.

DataFusion query templates belong to the compiled batch graph. Stateless
forks of that graph share its templates, including forks used by Python
`compute` and table `collect`. Each execution binds the current rows. With
one input partition, an eligible template hit can skip session creation.
See [the Python API](python-api.md#reusable-programs-and-collection) for
query eligibility and [symbolic compiler design](../symbolic-design.md#compile-cache-and-inspection)
for runtime cache keys and invalidation.

For direct multi-input joins with one input partition, a fragmented
table shares its original batch list until DataFusion requests a scan.
The scan takes references only to requested columns and keeps each
fragment's row count, even for a zero-column projection. These scans skip
template capture because the projected schema can differ from the original
input. DataFusion still chooses the build side and controls spilling.

Eligible immutable row-local stream SQL reuses the same compiled DataFusion
expression steps as stream expressions. The first input still determines the
partition policy and goes through logical and physical planning. A simple
[two-column filter](#uint64-filter-predicates) can immediately use the compiled
steps from that plan, skipping the generic DataFusion execution stream.
Other eligible queries begin reuse on the next matching input. Later calls
with the same query, input alias, exact schema and partition count avoid
rebinding and scheduling a new physical plan. Filter state is fresh for each
call. Selected UDFs, non-immutable functions, aggregates, sorts, limits and
unsupported plan shapes stay outside compiled row-local evaluation. This
reuse does not change configured DataFusion partition policy or aggregate
reduction order. Stream callback metrics cover both paths.

For single-partition stream SQL with one alias and no selected UDFs, a
bounded sort on plain columns over an unordered in-memory scan can reuse
the empty scan, ordering and limit. A single filter comparing a column
with a literal can also be rebound between that scan and the sort.
Each batch gets a new DataFusion sort and a fresh dynamic filter.
The previous batch's cutoff cannot exclude later values. More complex
bounded sorts keep replanning.
Direct `BatchOperator::process` calls on a reused `SqlOperator` or
`ExpressionOperator` also use the operator's private runtime. Compiled
batch graphs, directly constructed `DataFusionRuntime` instances and
snapshot SQL retain their existing planning rules for bounded sorts.

Batch expression nodes with a proven column-only projection and an exact input
schema can reuse the Arrow arrays. This covers projection nodes around symbolic
SQL declarations as well as projections in native expression graphs. The
direct path checks the existing result limits of 100 million rows and 1 GiB of
visible Arrow data. A result that exceeds either limit on the direct path uses
DataFusion collection, which may coalesce record batches. Node timings include
either route. DataFusion query metrics record actual DataFusion executions.

When a batch plan fuses consecutive expression nodes, each stage checks the
same row and visible-byte limits across all chunks and workers. A pass-through
slice can keep a larger input buffer alive. The stage charges the visible
slice for each output column using Arrow's `get_slice_memory_size`. For
nested and view arrays this can include complete child arrays or backing
buffers. State and checkpoint budgets are independent.

Within an unfiltered native batch projection, multiple `Float64` outputs can
share a pass over their inputs. Eligible expressions include products divided
by a constant and larger trees of additions, subtractions, multiplications
and divisions. With one execution lane, the group must reuse at least one
arithmetic result. Expressions that only read the same input columns stay on
the per-column path in that case. The evaluator preserves operand order and
shares identical results across aliases. Other columns keep their existing
evaluators. Small ranges and batches with nulls in any participating input
use the original per-column path.

## Configuration

`DataFusionConfig` is part of project-v3 and is also available through Rust's
`PipelineBuilder::with_datafusion_config`. Python builders use the immutable
`with_datafusion_config(...)` method.

| Field                      | Default   | Meaning                                                                                                                                          |
|----------------------------|-----------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| `batch_size`               | `8192`    | DataFusion execution batch size                                                                                                                  |
| `target_partitions`        | `1`       | Requested count in `fixed` mode                                                                                                                  |
| `parallelism_mode`         | `fixed`   | `fixed` preserves explicit behavior; `auto` uses trusted facts; `auto_rows` uses input rows; `auto_plan` pins proven batch row projections to p1 |
| `max_partitions`           | `32`      | Requested-partition cap for `auto`, `auto_rows`, and `auto_plan`                                                                                 |
| `min_rows_per_partition`   | `65536`   | Row-based work cap in every mode, including `fixed`                                                                                              |
| `small_rows_threshold`     | `10001`   | Smaller automatic-policy workloads remain p1                                                                                                     |
| `enable_rolling_rewrite`   | `true`    | Enables bounded windows, ordered cumulative AVG, grouped aggregates and dimension joins                                                          |
| `collect_diagnostics`      | `true`    | Collects plan strings and physical metric traversal                                                                                              |

The project schema accepts non-negative numeric values for compatibility with
external-only plans, which never create a DataFusion runtime. When a project
does execute a table expression or SQL node, every numeric value is validated
as positive before DataFusion is initialized. Omitted fields use their
defaults. `parallelism_mode="auto"`, `"auto_rows"`, and `"auto_plan"` are
opt-in.

Auto mode calculates:

```text
requested = min(available_parallelism, max_partitions)
effective = min(requested, ceil(rows / min_rows_per_partition), active_entities)
```

Inputs below `small_rows_threshold`, single-entity inputs, and inputs without a
trusted positive `calc_flow.datafusion.active_entities` metadata value use one
partition under this entity-based policy.

Batch graphs containing a SQL node with more than one input alias use a
whole-run row policy instead. Before the first node executes, the runtime sums
the external table input row counts with saturation and freezes:

```text
requested = min(available_parallelism, max_partitions)
effective = min(requested, ceil(external_table_rows / min_rows_per_partition))
```

Empty inputs and totals below `small_rows_threshold` still use one partition.
The policy applies to every SQL and expression node sharing that run's session,
so an earlier small node cannot pin a later multi-input query to one partition.
Each execution makes a fresh decision. Multi-input SQL includes joins, unions,
subqueries and declarations with unused aliases; the policy does not classify
join algorithms or infer their output size. Filtering, fan-out and derived
inputs can make the external row count differ from later work, so it is a
heuristic rather than an optimal partition estimate. The runtime never scans
rows to choose its partition count.

Single-input batch graphs, standalone DataFusion runtimes and stream nodes keep
the entity-based policy. Fixed mode is unchanged. Session creation remains lazy
and its first-query phase timing retains the initialization cost.

`parallelism_mode="auto_rows"` is a second opt-in policy for graphs without
trusted active-entity statistics. Input rows remain the primary work cap
(`requested = min(available_parallelism, max_partitions)`;
`effective = min(requested, ceil(rows / min_rows_per_partition))`), while a
trusted `calc_flow.datafusion.active_entities` value, when present and valid,
can only lower that count. Unlike `auto`, a missing, malformed, zero, or
row-count-exceeding entity value is ignored rather than pinning the run to one
partition; inputs below `small_rows_threshold` and single-entity inputs still
use one partition. Python callers can attach the trusted count with
`Batch.from_pyarrow(..., active_entities=n)` or `Batch.from_array(...)`; the
engine additionally validates that the value is positive and no larger than the
input row count. Batch graphs containing multi-input SQL use the same
whole-run external-row policy as `auto`. The default remains `fixed`.

`parallelism_mode="auto_plan"` is a separate batch opt-in. If every graph node
is a proven simple row-local projection, the run freezes one partition and
reports `row_local_projection`. Native expressions and SQL nodes use the same
SQL AST proof. It rejects filters, aggregates,
windows, ordering, joins, subqueries, CTEs, limits, and other complex shapes;
those workloads use the same external-row policy as `auto_rows`. Standalone and
streaming runtimes retain the `auto_rows` fallback. No policy scans input rows
or changes the default.

Input registration is not a parallelism ceiling. With more than one effective
target partition, DataFusion's round-robin repartition increases row-local scan
parallelism to that effective count, so registering an input table as one
`MemTable` partition does not keep projection or filter execution single-core.
The effective partition decision described above (fixed mode or the opted-in
`auto` policy) is therefore the SQL parallelism control; splitting the input
into extra table partitions does not add parallelism for this workload.
Partition-preserving DAG envelopes are disabled.

## Telemetry

Batch `RunResult.datafusion_metrics` and a directly constructed
`DataFusionRuntime` keep the history of successful DataFusion queries.
The `collect_diagnostics` setting controls the detail in those records.
The long-lived runtimes used by SQL, snapshot SQL and expression stream
operators skip query history, plan text and recursive physical metrics
for both settings. Use runner callback metrics to observe stream execution.

Each `DataFusionQueryMetric` records configured, requested and effective
partitions; the host capacity; decision inputs and reason; input and output row
counts; per-output-partition rows; spill bytes; physical operator counts; total,
window, and repartition/sort compute; and phase timings. The recorded
`parallelism_mode`, `rolling_rewrite_enabled`, and `diagnostics_collected`
values make rollback state explicit.

For the whole-run batch policy, `decision_active_entities` is null and
`decision_active_entities_source` is `batch_multi_input_sql`;
`decision_input_rows` is the total external table row count. Per-query
`input_rows` and entity metadata continue to describe that query's actual
bindings.

Set `collect_diagnostics=false` when plan text and recursive physical metrics
are not required. Planning and execution continue unchanged, while plan strings
are empty and the expensive traversal is skipped. Set
`enable_rolling_rewrite=false` to disable native rolling and cumulative AVG rewrites,
grouped aggregation and dimension joins. Eligible native projections have
separate admission rules and can still run with this option disabled.
Set `parallelism_mode="fixed", target_partitions=1` for the
fixed single-partition execution.

## Fair benchmark and evidence gates

The [compiled Batch expression benchmark](../../benchmarks/test_batch_expression_parity.py)
compares native and SQL declarations for projection, cumulative average, and
cross-section mean. It uses the same input and expected output for both
declarations and times the compiled plan through Arrow output. This comparison
covers those three workload shapes.

The comparison benchmark runs Calc Flow and raw DataFusion in the same binary
with identical input batch boundaries, session configuration, and normalized
physical plan. Fair profiles always disable the rolling rewrite. Current runs
accept p1 and p4 through `--partitions`. The binary constructs its
own runtime after parsing: `serial-control` uses one Tokio worker, while
`matched-adaptive`, `matrix`, and `attribution` use four. It does not inherit a
host-dependent Tokio pool from the environment.

```bash
cargo bench -p calc-flow --bench sql_datafusion_performance -- \
  --profile matched-adaptive --samples 20 --warmups 2 \
  --output target/sql-datafusion/matched-first.json

python scripts/verify_sql_datafusion_performance.py \
  target/sql-datafusion/matched-first.json \
  --repeat target/sql-datafusion/matched-second.json \
  --serial-control target/sql-datafusion/serial-first.json \
  --minimum-samples 20 --require-stable --require-p1
```

A relative `--output` is anchored at the workspace root, so the report lands at
the same path no matter which directory the harness runs from.

Besides the two rolling workloads, every profile also measures five operator
scenarios: `projection`, `filter` (a float predicate; the Calc Flow-only
UInt64 modulo specialization would diverge the normalized plan hash),
`group_by` (one output row per symbol), `join` against a per-symbol
`dimension` side input, and `asof_join` against a sparse per-symbol time series.
The ASOF case checks for `AsOfJoinExec` in both engines and verifies predecessor
matches and unmatched rows with an independent oracle before timing. These
cases record `window: 0` and their true output
cardinality in `output_rows`, because `filter` and `group_by` change the
output row count; partition rows, skew, and their evidence checks follow
`output_rows`. P1 budgets continue to bind only the two rolling workloads.

The operator scenarios complete in single-digit milliseconds per sample at
the profile scales, below the structural resolution of the 10% CV stability
gate on shared hosts. `--require-stable` therefore skips the CV check for
per-sample medians under a 20 ms floor and prints an explicit skip note, the
same pattern as the P1 below-calibration-spec skip; medians at or above the
floor remain gated.

The verifier fails closed on configuration, batch-boundary, plan, correctness,
sample, stability, CV, RSS, or P1 threshold mismatches. It suppresses a speedup
conclusion whenever the two physical plans are not comparable.
The machine-readable contract is
[`sql-datafusion-performance-v1.schema.json`](../../schemas/sql-datafusion-performance-v1.schema.json).
Because the measured SQL relation has no outer `ORDER BY`, correctness is
aligned by the unique `(symbol, event_time, sequence)` key outside the timed
envelope; canonical key order, null/NaN masks, and values must then match. This
does not add a global sort to either measured physical plan.

`--require-p1` applies one conjunctive gate to the matched-adaptive report and
its serial control: effective p4 execution for the 1m-row, 64-entity
`sma_20` and `dual_sma_spread` workloads, absolute Calc Flow latency budgets
of 90 ms and 110 ms, paired ratios of at most 1.30x and 1.20x, and p4 peak
RSS within 1.5x of the p1 serial control, with latency and ratio read as the
better of the two independent repeats. The absolute budgets bind only at or
above the 16-logical-core calibration specification
(`environment.available_parallelism >= 16`); smaller hosts, such as GitHub
hosted runners, pass with an explicit stdout note instead, like
`note: P1 sma_20 absolute latency budget 90 ms skipped: available_parallelism=4 is below the 16-core calibration spec`.
The paired-ratio and RSS budgets bind on every host. Failures name the
measured value and the threshold, for example
`P1 sma_20 Calc Flow latency 117.3 ms exceeds 90 ms`.

The P4 report assigns the same-binary gap to execution, fixed envelope,
materialization, and the directly timed run/session envelope, and then applies
the P5/P6/P7 evidence thresholds. The analyzer itself requires a clean release
build with at least 20 pairs, so a diagnostic smoke report cannot emit gate
decisions:

```bash
python scripts/analyze_sql_datafusion_attribution.py \
  target/sql-datafusion/attribution.json \
  --output target/sql-datafusion/attribution-analysis.json
```

The manually dispatched SQL/DataFusion matrix runs the current P3 grid for
100k, 1m, and 2.1m rows; 1, 4, 16, and 64 active entities; p1 and p4;
batch sizes 4096 through 32768; and both SMA workloads. Five-pair screening
retains the latency/RSS Pareto frontier. Candidates receive two independent
20-pair runs. Both the paired and
matrix jobs upload their measured reports with `if: always()`, so a failed
stability or P1 verification still leaves its evidence behind; stability
failures name the measured value against the threshold, for example
`cases[0].raw_datafusion CV 12.4% exceeds 10%`.

## UInt64 filter predicates

The logical optimizer specializes Boolean modulo comparisons when the input
schema proves a `UInt64` column and DataFusion has widened it to
`Decimal128(20, 0)`. A positive, representable divisor and non-negative,
representable comparison constant allow the equivalent UInt64 operation.
All six ordinary comparisons and either comparison orientation are covered;
the full UInt64 domain and null behavior are preserved. Unproved types,
casts, literals and zero divisors retain DataFusion's original expression and
error behavior. Projected arithmetic is not specialized by this filter rule.

For power-of-two divisors, the optimizer uses a bit mask to compute the
remainder. A compiled row-local stream filter comparing that masked
`UInt64` column with a `UInt64` literal for equality avoids a temporary
integer array. Its general path builds the Boolean bitmap directly and
preserves the column's nulls.

For any predicate whose filter projects exactly two primitive columns,
the compiled path avoids storing a shared list of selected rows or ranges.
For at least 1,024 rows and two null-free `Int64`, `UInt64` or `Float64`
columns, it counts matches to size the output, then selects both columns
together in input order. For Arrow primitive arrays it reads the sliced
value buffers directly and builds typed arrays from the two output vectors.
This avoids temporary buffer lists and preserves floating-point bit patterns.
A null predicate excludes the row. A single contiguous run in a bitmap
word can be copied as a range. For scattered matches the kernel decodes
four positions at a time, appends the corresponding values to both columns
and copies any remaining matches individually. Other primitive pairs use
separate Arrow kernels. Other output shapes keep Arrow's default
filtering strategy.

For the same null-free pair with masked equality and no projection inside
the filter, the kernel packs up to 64 matches into a word using precomputed
bit positions. It reuses the first word while the corresponding masked
values agree. At the first difference it resumes packing from that group
of 64 rows. Different values can still select the same rows, so the kernel
allocates space for subsequent words only when the selection changes.
It checks the final partial word separately.

If every word and the tail confirm a fixed spacing between matches, the
kernel reads each column at that stride. Strides of 2, 4 and 8 use fixed-size
groups and include the first value of an incomplete final group. The kernel
checks the actual values even for a declared sequence column. Irregular
patterns use the joint selection loop above.

First-batch reuse requires a single filter over two numeric columns of the
64-bit types above. A scan can prune columns before the filter. The filter
itself must keep both columns and use a direct comparison with a non-null
numeric literal or the masked equality above. An optional final projection
can select or rename two columns. The compiled serial path supports nulls.

An asynchronous stream job can split one null-free record batch of at least
262,144 rows into blocks. This applies to prepared
expressions and eligible row-local SQL filters, including the first batch.
If the first 64 rows all match, the serial kernel checks the whole record
so a complete match can share the input buffers. An individually selected
block is copied to avoid retaining its parent record.

The job processes up to four blocks at a time, limited by the Tokio worker
count and the job's compute pool. It balances the rows across workers and
groups, rounding each block up to a multiple of 64 rows. Blocks contain
65,536 to 262,144 rows, with a possibly shorter final block. For example,
four workers can process a million rows in a single group. If the job's
row or byte limit cannot cover the larger group, the filter uses 65,536-row
blocks and admits each one as capacity becomes available. Workers check
for cancellation before and after each block.

A filter starts only the workers it needs. It acquires the compute pool
client once per record and shares the job's cancellation and deadline state
across blocks. Each block still waits independently for its budget and
result. If the operator stops waiting, the job retains the unfinished
tickets and their task names to report any late failures.
Other operators can grow the shared pool to its configured width. Completed
blocks count toward the group limit while an earlier block is pending.
The operator emits one ordered output message after all groups succeed.
The message can contain more Arrow chunks. Single-worker runtimes, synchronous
sessions and jobs without enough capacity for one block stay on the serial
path. The block limit bounds work in progress. The job also retains the
input and the accumulated output until delivery.

On a single worker, a large managed filter with masked equality can process
smaller blocks in order on the calling task. It samples the spacing of matches
to target 64 KiB per output column, then checks every row in each block.
The resulting Arrow chunks still travel in one message per input batch.

When one group covers the entire record, the workers can reuse output
allocations across messages in the same job. The configured limits must
cover a full group plus 4 MiB of idle storage. This check uses the configured
limit. The idle storage is additional to active work and does not reserve
admission credits. The job keeps at most eight cleared vectors, each for
16,384 to 65,536 selected 64-bit values (128 to 512 KiB). A worker reuses
a vector only when its capacity exactly matches the new column length.

If the job has no idle vectors, the submitting task can reserve capacity
for a masked UInt64 filter. It samples the first and last complete 64-row
groups and any partial tail for regularly spaced matches. These empty
vectors count toward the same 4 MiB limit. Workers still check every row.
If a block has a different number of matches, it uses a vector sized for
the actual result.

Each vector returns to the job only after its last Arrow reference is gone,
including slices exported to Python. Holding results can therefore require
new allocations. Closing the job releases its idle storage. Outputs held
by the caller remain readable and cannot keep the cache alive.

This rule is independent of `enable_rolling_rewrite`. The original benchmark
query retains `sequence % 4 = 0`; the separately named
`filter_uint64_modulo` diagnostic uses explicit UInt64 literals. A typed-query
comparison and a same-query revision comparison answer different questions.
Physical-plan matching remains mandatory for the fair benchmark above.

## Ordered batch queries

A single-node finite plan can exploit the order of the current Arrow inputs
when it has one input partition per table and no selected UDFs. Each execution
checks all relevant batch boundaries before it emits any rows. Ineligible
queries keep their existing execution path. These optimizations do not apply
to streams or graphs with downstream nodes.

- `CalcFlowOrderedAsofExec` handles the zero-tolerance left join that selects
  the first right row per key and timestamp using `ROW_NUMBER()` ordered by
  descending UInt64 sequence. The two tables need nondecreasing, non-null
  microsecond timestamps and Utf8 keys. The projection is a left UInt64 column
  and a right Float64 column. Null keys never match. Null sequences win and
  equal sequences retain the first right row. A probe indexes only the
  current timestamp. The index keeps right row positions and reads the
  winning prices from the input. A complete right timestamp group with
  strictly increasing keys matching the left probe in order can bypass
  the index. This requires non-null keys and non-null right prices.
  When a whole output batch matches a contiguous range of complete groups
  in one right batch, the output can share the immutable Arrow price buffer.
  This also works for unique unsorted keys in matching order. The probe
  verifies uniqueness with a set for unsorted groups. Consecutive groups
  with identical string bytes and relative offsets reuse that check.
  Both sides can share the time order check if every timestamp array is
  the same Arrow object and the probe uses the same tile size.
  Sharing requires the reported right price buffer capacities to fit the
  output price column rounded up to 64 bytes. Adjacent slices of the same
  allocation count once. If some batches require copies, the result can
  retain both the shared buffers and the copied batches. An external
  Arrow owner may hold additional data beyond the capacity reported through the Arrow interface.
  Groups above 4,096 rows, groups split across more than
  four probe pieces, and heavily fragmented large inputs fall back.
  This route is independent of the rolling switch. It does not handle
  general predecessor searches with `ASOF JOIN`.
  When the generic `CalcFlowAsofJoinExec` handles this equality pattern,
  it probes the original left batches in sequence. The right index keeps
  a timestamp and position per winner. Equal timestamps use the original
  sequence column to select the winner. Output chunks may span several
  left batches. For fixed-width primitive outputs, the executor can gather
  both columns one chunk at a time. Right positions encode the batch and
  row in 32 bits each when the right batch count fits within one output
  chunk's row limit and each batch has at most 2³² − 1 rows. Otherwise
  the executor combines the projected right columns before indexing.
  Nonprimitive outputs keep the original projection and take operations
  on their respective sides to preserve Arrow layout and byte accounting.
- `CalcFlowOrderedAvgExec` handles a sequence column and one built-in
  `AVG(Float64)` with `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`.
  It requires one Utf8 partition key and a strictly increasing global
  (microsecond timestamp, UInt64 sequence) pair in ascending order. All four
  inputs must be non-null and the values finite. Execution keeps a running
  sum and count per key, up to 4,096 keys, and a two-byte key ID per row.
  This path counts as one rewritten window. A bounded frame, outer sort or
  filter, tied ordering pair, or disabled rolling rewrite keeps the original
  planner. Both ordered paths also skip large inputs with very small batches
  to bound per-block metadata. As with any SQL query, use an outer `ORDER BY` to require a
  particular result order.

Both routes keep a single output partition and enforce the usual result
limits. The ordered join can probe up to four left slices concurrently,
bounded by the effective partition count and available work. Its physical
plan reports this limit as `parallelism`. Results are delivered in left
input order. The cumulative AVG scan is serial.

The native interval join (`CalcFlowBandJoinExec`) builds its right index
directly from the original batches, preserving the source order of ties.
It writes nullable sequences and products directly into Arrow builders for
each output batch. Partitions read the original left batches in strides
without concatenating their columns. For evenly spaced unique right times,
a complete matching window with consecutive offsets can be copied in order
when it fits in the current output batch. Partial windows, gaps and ties
keep the per-offset checks.

## Shared sorting for SQL windows

Independent stacked windows can share a sort when their `PARTITION BY`
expressions match and the outer `ORDER BY` extends the inner ordering.
For example, sorting by `ts, seq` within each partition also satisfies
`ORDER BY ts`. The optimizer can evaluate the more specific ordering first.
It preserves the original order of evaluation when the outer window reads
an inner window's result or when the sort directions disagree.
This optimization is independent of `enable_rolling_rewrite`.

## Rolling rewrite boundary

The bounded rewrite accepts bounded `ROWS ... PRECEDING AND CURRENT ROW` windows
over `AVG(Float64Column)`, with compatible `COUNT` guards for the same value
column and frame. It requires simple partition columns, ascending non-null
microsecond event-time and sequence columns, supported key encoding, and
DataFusion's physical `InputOrderMode::Sorted` guarantee. Adjacent partition
ranges are scanned directly; only the last partition's window state survives
into the next input batch. The route does not infer ordering from input values.

COUNT/AVG queries use SQL sum/count transitions, adding the incoming value
before retracting the outgoing value. Counts are non-null Int64 and include
NaN values while excluding nulls. The route preserves DataFusion's NaN,
infinity and overflow behavior, including their effect on later frames.
DataFusion's optimized `COUNT(1)` is eligible only when a same-frame AVG proves
the corresponding value column non-nullable. Full-window guards are retained:
ten-row SMA(20) queries still have no full-window values.

Queries newly admitted by COUNT use SQL transitions for every rewritten AVG
stage. If any window stage cannot meet the compatibility proof, the entire
query retains DataFusion's window operators. Unsupported expressions, casts,
filters, distinctness, null-treatment options, ordering, frames, aggregates
and key types record a fallback reason instead of partially rewriting the
query. Map keys, including unsupported nested encodings, therefore retain the
ordinary DataFusion path.

Bounded AVG-only queries use the shared Native compensated sliding sum and divide only
at readout. They preserve DataFusion's sticky-NaN policy: once a NaN enters a
partition, later rewritten AVG results in that partition remain NaN. This is
not a bitwise sum/count equivalence promise on arbitrary floating inputs. The
single numeric contract participates in Native checkpoint identities, and state
carrying prior rolling-kernel identities is rejected rather than migrated.
Finite comparison tolerances and special-value classifications are checked by
the corresponding numerical fixtures.

A separate composite rewrite recognizes the rolling-age expression formed by
`COUNT(*)`, `array_position(array_agg(price), MAX(price))`, and the outer casts.
All three windows must reference the same Float64 column and bounded row frame,
without filters, distinctness, or null-treatment changes. The rewrite uses a
sliding accumulator that counts NULL row positions and retains the oldest tied
maximum. An all-NULL frame follows `array_position`'s null-safe comparison and
uses its oldest NULL. Other projection expressions must remain simple input columns; extra
or partially matching windows retain the ordinary DataFusion path.

Retained-window updates are amortized `O(1)` per value. Sorting, partitioning,
scanning and Arrow output construction remain part of full-query cost.

## Canary and rollback

For a release candidate, retain `fixed` as the default and test auto mode at 5%
of eligible jobs, then 25%, then 100%. Advance only when two nightly reports
have matching fingerprints, `CV <= 10%`, no unexplained spill, correct output,
P1 latency/ratio targets, and RSS within the documented guards.

Rollback in this order:

1. Set `enable_rolling_rewrite=false` if a window semantic or memory signal fires.
2. Set `parallelism_mode="fixed"` and `target_partitions=1` for latency, RSS,
   spill, or skew regressions.
3. Set `collect_diagnostics=false` only to remove observational overhead; this
   does not change query results or physical planning.
