# Table engine Rust API

[Engine index](README.md)

See [SQL operators](#sql-operators) for DataFusion configuration and
[stream compilation](#stream-compilation-and-continuous-runtime) for plan
validation. Table streams execute through [caller-driven sessions](#caller-driven-stream-sessions)
or an [owning runner with recovery](#continuous-execution-and-recovery).

## Expression pipeline

This native implementation example is exercised by
[`crates/calc-flow/examples/expression_pipeline.rs`](../../crates/calc-flow/examples/expression_pipeline.rs)
and computes the same `[3, 7]` result as the Python expression quickstart:

```rust
use std::{collections::BTreeMap, sync::Arc};

use calc_flow::{
    Batch, BatchMetadata, ExecutionOptions, ExpressionOperator, PipelineBuilder, UdfRegistry,
};
use calc_flow::arrow::{array::Int64Array, record_batch::RecordBatch};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let plan = PipelineBuilder::new("totals")?
        .add_node(
            "calculate",
            Box::new(ExpressionOperator::new(
                "calculate",
                "total = a + b",
                Vec::new(),
                None,
                Vec::new(),
            )?),
        )?
        .compile_batch(&UdfRegistry::new().snapshot())?;
    let input = RecordBatch::try_from_iter(vec![
        (
            "a",
            Arc::new(Int64Array::from(vec![1, 3])) as Arc<dyn calc_flow::arrow::array::Array>,
        ),
        ("b", Arc::new(Int64Array::from(vec![2, 4])) as _),
    ])?;
    let result = plan
        .execute(
            BTreeMap::from([(
                "input".into(),
                Batch::table(vec![input], BatchMetadata::default())?,
            )]),
            ExecutionOptions::default(),
        )
        .await?;
    let output = result.outputs["output"].table_payload()?;
    let totals = output.batches()[0]
        .column_by_name("total")
        .expect("expression output contains total")
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("total is an Int64 column");

    assert_eq!(totals.values(), &[3, 7]);
    println!("calculated totals: {totals:?}");
    Ok(())
}
```

`PipelineBuilder` consumes and returns itself, so partially built graphs cannot
be mutated through aliases. Compilation validates ports and topology and binds
an immutable `UdfRegistrySnapshot`. `BatchExecutionPlan::execute` is
asynchronous and accepts only `Batch` values.

`BatchExecutionPlan::fork_stateless(&self) -> Option<Self>` creates an
independent plan in constant time. Forks share the compiled graph and its
DataFusion query templates and can execute concurrently with separate inputs
and run state. A plan containing an external batch operator returns `None`.
Compile a separate plan in that case.

### Engine boundary

`ExpressionOperator`, `SqlOperator`, `RollingOperator`, and
`CrossSectionOperator`, exact-schema table `UnionOperator`, and
`WindowAggregateOperator` are built-in operators that implement both
`BatchOperator` and `StreamOperator`, as do `StreamJoinOperator` and
`StreamAsofJoinOperator`. Finite joins own fresh run-local state. Add them through
`PipelineBuilder::add_node`, which accepts a
`NodeOperator` conversion from a boxed built-in, custom batch operator, or
custom stream operator.

Every operator implements `OperatorMetadata: Send + Sync + Any`, so concrete
operator types must satisfy `'static`; they cannot borrow non-static data.
The bound does not require an operator instance to live forever.
Custom finite operators implement
`BatchOperator`, whose `BatchOperatorContext` carries the run-scoped context;
custom continuous operators implement `StreamOperator`, whose
`StreamOperatorContext` carries the stream-job context, operator identity,
current input watermark, late-row counters, and read-only access to declared
job-static batches through `static_input(name)`. External operators resolve
through `ProviderRegistry` and lifecycle-specific factories, covered below.

`BatchExecutionPlan::datafusion_config()` returns `Option<DataFusionConfig>`:
`None` means the plan is external-only and owns no table resources, so its runs
create no DataFusion session or UDF snapshot.
`BatchExecutionPlan::requires_datafusion()` returns the classification alone.
Ordinary DataFusion queries share a session that initializes on demand during
the run. A query that preserves input order uses a dedicated serial runtime
with the same memory pool. An admitted Arrow column projection or a matching
query template can finish without creating a DataFusion session.
`DataFusionConfig` keeps `parallelism_mode=Fixed` and
`target_partitions=1` as its compatible default. Opt-in `Auto` freezes a
whole-run external-row policy for batch graphs containing multi-input SQL, and
opt-in `AutoRows` derives the request from input rows without requiring trusted
entity statistics. `AutoPlan` additionally pins a batch graph to one partition
when every native expression or SQL node is a proven simple row-local projection.
It uses the external-row policy for other shapes. Other `Auto` graphs and
runtimes additionally require the trusted `calc_flow.datafusion.active_entities` batch metadata value;
`AutoRows` and the standalone/streaming `AutoPlan` fallback use input rows
instead. No policy scans input rows. See
[SQL and DataFusion performance controls](sql-datafusion-performance.md) for
the complete configuration, telemetry, benchmark, and rollback contract.

## SQL operators

`SqlOperator::new` declares the input aliases that become operator ports. It
accepts one read-only `SELECT` or CTE. Connect upstream node outputs to those
aliases with `Edge`/`PortEndpoint`, or leave them unconnected as graph inputs.
DDL, DML, utility commands, and multiple statements are rejected before
execution. The canonical SQL example is
[`crates/calc-flow/examples/02_sql_join.rs`](../../crates/calc-flow/examples/02_sql_join.rs),
which joins `orders` to `fees` for `net = amount - fee`, then doubles the net
amounts in an expression stage:

The run-scoped physical planner can rewrite bounded ascending `AVG(Float64)`
windows and compatible same-column, same-frame `COUNT` guards through the
crate-private `CalcFlowRollingExec`. AVG-only queries use the shared compensated
sliding-mean contract and sticky-NaN policy; queries admitted by COUNT use SQL
sum/count transitions throughout. The optimizer requires proven partition/order keys and sorted
physical input. Any logical eligibility fallback keeps the original DataFusion
plan for the whole query, including AVG-only queries. If physical rewriting
cannot cover every candidate window in
a query containing COUNT, the planner restores the original DataFusion plan
and reports zero rewritten windows. Only logically eligible AVG-only queries
can retain successful partial physical rewrites when other windows miss the
supported physical shape and remain on DataFusion. See the
[rolling rewrite boundary](sql-datafusion-performance.md#rolling-rewrite-boundary)
for exact eligibility and numerical semantics. `DataFusionQueryMetric`
reports the candidate/rewrite counts, stable fallback reasons, configured and
effective partition counts, and the physical plan. Fixed parallelism is
adapted downward below 65,536 input rows per useful partition and is never
increased above `target_partitions`. Auto mode is bounded by
`max_partitions`, work rows, and trusted active-entity statistics.

```rust
use std::{collections::BTreeMap, sync::Arc};

use calc_flow::{
    Batch, BatchMetadata, ExecutionOptions, PipelineBuilder, SqlOperator, UdfRegistry,
};
use calc_flow::arrow::{array::Int64Array, record_batch::RecordBatch};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let result = plan()?
        .execute(inputs()?, ExecutionOptions::default())
        .await?;
    let output = result.outputs["output"].table_payload()?;
    let net = output.batches()[0]
        .column_by_name("doubled")
        .expect("sql output contains doubled")
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("net is an Int64 column");

    assert_eq!(net.values(), &[140, 216, 72]);
    println!("doubled net amounts: {net:?}");
    Ok(())
}

fn nodes() -> calc_flow::Result<PipelineBuilder> {
    PipelineBuilder::new("orders-and-fees")?
        .add_node(
            "join",
            Box::new(SqlOperator::new(
                "join",
                "SELECT orders.order_id, orders.amount - fees.fee AS net \
                 FROM orders JOIN fees ON orders.order_id = fees.order_id \
                 ORDER BY orders.order_id",
                vec!["orders".to_string(), "fees".to_string()],
                Vec::new(),
            )?),
        )?
        .add_node(
            "double",
            Box::new(calc_flow::ExpressionOperator::new(
                "double",
                "",
                vec!["order_id".into(), "net * 2 AS doubled".into()],
                None,
                Vec::new(),
            )?),
        )
}

fn plan() -> calc_flow::Result<calc_flow::BatchExecutionPlan> {
    nodes()?
        .connect(calc_flow::Edge::new(
            calc_flow::PortEndpoint::new("join", "output")?,
            calc_flow::PortEndpoint::new("double", "input")?,
        ))?
        .compile_batch(&UdfRegistry::new().snapshot())
}

fn inputs() -> Result<BTreeMap<String, Batch>, Box<dyn std::error::Error>> {
    let orders = RecordBatch::try_from_iter(vec![
        (
            "order_id",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as Arc<dyn calc_flow::arrow::array::Array>,
        ),
        ("amount", Arc::new(Int64Array::from(vec![75, 120, 40])) as _),
    ])?;
    let fees = RecordBatch::try_from_iter(vec![
        (
            "order_id",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as Arc<dyn calc_flow::arrow::array::Array>,
        ),
        ("fee", Arc::new(Int64Array::from(vec![5, 12, 4])) as _),
    ])?;
    Ok(BTreeMap::from([
        (
            "orders".into(),
            Batch::table(vec![orders], BatchMetadata::default())?,
        ),
        (
            "fees".into(),
            Batch::table(vec![fees], BatchMetadata::default())?,
        ),
    ]))
}
```

`SqlAggregateOutputMode::{Snapshot, Changelog}` selects the visible relation
emitted by a streaming SQL aggregate. `Snapshot` is the default and emits the
complete cumulative relation after every input batch. Call
`SqlOperator::set_aggregate_output_mode(SqlAggregateOutputMode::Changelog)`
before stream-state admission to emit only changes;
`aggregate_output_mode()` returns the declared selection.

Changelog requires one compact single-alias stream aggregate. It rejects batch,
non-aggregate, multi-alias, latest-relation, and shapes without compact support,
as well as outer `ORDER BY`/`LIMIT`. Every `GROUP BY` expression must appear
exactly once in the final projection as the same typed expression or an alias,
without a cast. The ordinary output fields are followed by non-null Utf8
`_cf_op`, containing `"retract"` or `"upsert"`; both operations carry a complete
projected row. Changes are ordered by internal group ID, with retract before
upsert. The diff covers `HAVING` transitions and exact floating-point bits,
omits unchanged rows, and resumes from restored committed state without
bootstrap upserts. See
[changelog aggregate output](streaming-guide.md#changelog-aggregate-output)
for the complete visibility, flush, and delivery contract.

## Snapshot SQL

`SnapshotSqlOperator::new(name, query, aliases, udfs)` declares a stream-only
read-only query over complete replacement relations. Set exact input and output
schemas with `with_ports`. Each incoming `Batch` replaces one alias's entire
relation; an empty table initializes or clears that alias. The operator waits
for every alias to initialize, then emits a complete result after each update.
Cross-source arrival order does not define an event-time atomic snapshot.

Input relations and results must fit their edge budgets as whole batches.
`StreamRuntimeConfig.sql_snapshot_state_budget` independently limits each
node's latest relations, replacement candidates, and held checkpoint captures.
Outputs currently connect directly to sinks and reject ExactlyOnce requests.
See the [native snapshot SQL contract](snapshot-sql-native.md) for accounting,
initialization, EOF, checkpoint, and recovery rules, and the
[Python streaming guide](streaming-guide.md#complete-replacement-snapshot-sql)
for application composition.

Use `SnapshotSqlOperator::new_aligned(name, query, aliases, udfs)` with
`with_ports` to query complete input relations at a shared application
version. Each direct source must be lossless and support exact replay.
The operator waits for all aliases to supply the same unsigned 64-bit
`cut_id` in `BatchMetadata` and includes that ID in the result.
See [version-aligned snapshot SQL](streaming-guide.md#version-aligned-snapshot-sql)
for ordering, pending state, and recovery.

## Rolling windows

`RollingOperator` evaluates native lag, delta, EWMA, RSI, ATR and aggregate outputs over
entity-partitioned, event-time-ordered rows. Its data-only `RollingSpec`
declares ordered `partition_by` and `sequence_by` keys, a non-null UTC
`timestamp[us]` `event_time` column, and one `RollingOutputSpec` per rolling
column: kind `lag` or `delta` — `primitive_version` 1, input and output
column names, and a positive `periods` distance; kind `count`, `sum`, `mean`,
`min`, `max`, `variance`, `stddev`, `argmax`, `argmin`, `rank`, `quantile`,
`unique_count`, or `decay` — `primitive_version` 1, input and
output column names, a positive frame, and `min_periods`, with `variance` and
`stddev` adding `ddof`; or the pair kinds `covariance` and `correlation` —
`primitive_version` 1, left and right input column names, an output column
name, a positive frame, `min_periods`, and `ddof`. Kind `ewma` carries
input/output names, a positive `span`, and positive `min_periods`; it emits nullable `float64` from the
unadjusted `alpha = 2 / (span + 1)` recurrence and shares constant state by
`(input, span)`. Kind `difference` embeds two `mean`, `variance`, `stddev`, or
`ewma` readouts and one output name. The leaves create and share state but are
not output columns; the operator writes their nullable `float64` difference
directly.
Kinds `rsi` and `atr` use `primitive_version: 1`, a positive `period`,
and nullable float64 output. RSI names one floating input; ATR names floating
`high`, `low` and `close` inputs. They require
`ROLLING_INDICATOR_STATE_LAYOUT_VERSION` (5). Identical operand/period groups
share one recurrence per entity, independently of output aliases. They reuse
the [native indicator numerical contract](../array-engine/rust-api.md#native-rsi-and-atr), including
complete-segment warm-up and null/NaN resets. Pure indicator nodes and nodes
combining indicators with Float64 Rows numeric outputs use the typed state-table
slab. Mixed nodes with other rolling families retain the general resource/worker
path until those families migrate.
Kind `cumulative_mean` carries an input, output, and positive `min_periods`;
it stores one count and arithmetic mean per entity. Kinds `cumulative_sum`,
`cumulative_min`, `cumulative_max`, and `cumulative_variance` carry numeric
input/output names and positive `min_periods`; variance also carries `ddof`
(`0` or `1`, default `1` in Python). They skip null/NaN and emit null below
`min_periods`; variance additionally requires `count > ddof`. Sum preserves
checked integer promotion, min/max preserve input types, and online mean/M2
variance emits `float64`, becoming NaN in the presence of infinity. These
summaries have constant size per entity. Supported primitive inputs use typed
Arrow transitions and ordered columnar stream buffering, including compatible
mixed stages with Mean or rolling outputs; other shapes retain the general
fallback.
`argmax`, `argmin`,
`rank`, and `unique_count` emit nullable `uint64`; `quantile` and `decay`
emit nullable `float64`. Extrema positions count rows back from the current
row and choose the oldest tie. Rank is zero-based ascending with the first
rank for ties; signed zero values tie and a singleton quantile is null.
Decay weights valid samples
linearly, newest highest.

MACD components use `RollingOutputSpec::MacdComponent` with
`MacdComponent::{Line, Signal, Histogram}` and require
`ROLLING_MACD_STATE_LAYOUT_VERSION` (6). The input accepts signed/unsigned 8–64-bit integers and
Float32/Float64, using the existing EWMA float64 conversion. The five positive u64 parameters default to fast/slow/signal
spans 12/26/9 and price/signal minima 1/1; fast must be less than slow. Minima
may exceed their spans. Components and aliases sharing the same input and all
five parameters advance one full recurrence per finalized row. A ready carried
line still advances the signal after a missing price. Selecting only histogram
keeps the complete 56-byte logical numerical group. Pure indicator nodes and
indicator nodes combined with Float64 Rows numeric outputs persist those bits in
layout-7 keyed recurrence columns; their declarations retain layout 6, or layout
5 for RSI/ATR-only nodes. Mixed nodes with other rolling families retain the
layout-5/6 bounded worker and checkpoint-preparation path until those families
migrate.
[`native_table_macd.rs`](../../crates/calc-flow/examples/native_table_macd.rs) shows
all three components over nullable integer prices.


Cumulative sum/min/max/variance retain
`ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION` (4) in declarations. Supported
primitive cumulative states use layout-7 keyed summaries with exact values,
including binary64 bits and wide integer totals; other shapes retain their
legacy writer. Pure row-window counts share validity-only history, while primitive
numeric and temporal lag groups use an O(1)-indexed raw history component, both in
layout 7. Other declarations retain their declaration layouts. Recovery
validates the layout, complete summary inventory, configuration, schema, kernel
and numeric contract before installing state. Unknown versions and incompatible
configurations fail closed.

A frame is `rows(size)` —
the `size` rows through the current row of the entity total order — or
`duration(micros)`: the exact-width event-time interval `(t − micros, t]`,
open at the lower bound and closed at the upper bound, with equal-time rows
ordered by `sequence_by`. `configuration_version` and `state_layout_version`
use their validated declaration constants. `configuration_version` is
`ROLLING_CONFIGURATION_VERSION` (1). Declarations without cumulative summaries,
EWMA or cumulative mean use `ROLLING_STATE_LAYOUT_VERSION` (1), while either recurrence requires
`ROLLING_EWMA_STATE_LAYOUT_VERSION` (2). These values belong to project
documents and configuration fingerprints. On the legacy columnar path, these
operators write `ROLLING_COLUMNAR_STATE_LAYOUT_VERSION` (3). That layout stores
one deterministic entity dictionary, projected retained history, a columnar
reorder buffer, recurrence state, and kernel/numeric-contract fingerprints.
Restore continues to read the declaration's v1/v2 layout. Descriptors and
pipeline capabilities for the legacy columnar writer report layout 3.
`allowed_lateness_micros` and a
`LatePolicySpec` of `Error` (envelope scope), `Drop` (metrics version 1), or
stream-only `SideOutput` (metrics and schema version 1) classify late rows
against the input watermark, and `RollingValuePolicy` is the frozen
`stateful_numeric_v1`, which preserves a null or NaN current or referenced
value.

Stream rolling state defaults to the JSON counter range,
9,007,199,254,740,991 rows and logical bytes, without a smaller implicit budget.
`RollingOperator::set_state_budget(StateBudget::new(...))` sets explicit row and
byte limits before graph compilation. For old-only operators, the charge covers accepted reorder rows,
retained per-entity history, keys, and state overhead; it excludes checkpoint
copies and process-wide resident memory. Input and watermark callbacks reject
state growth before committing it, and restore rejects an oversized snapshot.
Old-only batch evaluation does not use this budget. Project-created operators use the
default, and this runtime limit does not change the project fingerprint.
The preceding retained-only rule applies to old-only nodes, including old-only
declarations that explicitly select layout 5 or 6.

For supported indicator/numeric slab nodes, `StateBudget::max_bytes()` covers the
state table's logical retained state under the standard checkpoint-copy
exclusion. For indicator nodes that remain on the legacy mixed-family path, it
instead bounds the whole operator's participating peak: committed state,
isolated candidates, all prepared output chunks, scratch and live encoded
checkpoint/restore segments. Mixed old rolling outputs participate too.
Shared allocations count once by ownership, while distinct copies count
separately. `StateBudget::max_rows()` still limits retained rows. The rule applies to
finite and streaming execution; it adds no serialized budget field or smaller
implicit default. Captures and unfinished workers retain their charges across
reset, and a lower budget must admit all live owners. These logical charges
exclude process RSS, independent pools/operators and transferred results.
The retained logical footprint counts observable Arrow buffer capacity/extent
and identifiable Array/container descriptors. It excludes private immutable
Buffer owner control blocks, whose identity cannot be inferred from the data
pointer; construction reservations can conservatively include that overhead.
Pure accounting owner-key/reservation indexes are not recursively charged;
they may only reference already funded owners and numeric charges. This
excludes no computational or payload containers and does not shorten their
funded lifetime when ownership moves into a lease.

Legacy layouts 5 and 6 preserve complete indicator groups and mixed old state
with strict schema/configuration/kernel/numeric-contract fingerprints. Preparation
runs through the controlled asynchronous worker path. Capture only attaches prepared bytes
for the exact state revision; an unprepared synchronous capture returns a
preparation error. Unchanged payload storage can be reused across epochs;
inventory descriptors remain epoch-specific. Managed recovery validates both
ordinary and terminal layout-5 state before connectors open.

Indicator finalization prepares the whole candidate and output before emission.
A preparation failure preserves pending rows, recurrence state, frontiers,
sequences and metrics. This does not retract earlier accepted input or
downstream chunks if emission later fails. See
[streaming indicator semantics](streaming-guide.md#native-table-indicators) and
the executable
[`native_table_indicators.rs`](../../crates/calc-flow/examples/native_table_indicators.rs).

The new `RollingOutputSpec::Rsi` and `RollingOutputSpec::Atr` variants require
Rust callers with exhaustive matches to update those matches.

`RollingSpec` and the project-v3 schema have no numerical selector. Sliding
floating sum, mean, dispersion and pair outputs use the single
`compensated-sliding-1` contract. Its identity contributes to kernel and
checkpoint fingerprints; restore rejects checkpoints carrying prior
rolling-kernel identities or earlier numerical markers instead of migrating
them. Start a new lineage for state written under an incompatible numeric
contract.

Validation rejects unknown fields, empty or duplicate keys, duplicate
or input-colliding output names, nullable or floating sequence columns,
non-numeric `delta`, `ewma`, `sum`, `mean`, `variance`, `stddev`, `covariance`,
and `correlation` inputs, `min` and `max` inputs outside the total-order types
(booleans, integers, floats, strings, dates, and `timestamp[us]` with no
timezone or UTC), a `min_periods` below one or — for `rows` frames only — above
the frame size,
a `ddof` outside 0 or 1, and ambiguous column references; `count` accepts any
input column. The output schema is the input schema followed by the declared
outputs in declaration order, each nullable. Lag, delta, `min`, and `max`
keep the input type; the other aggregates follow the frozen output-type
table:

| Kind                           | Input            | Output type       |
|--------------------------------|------------------|-------------------|
| `ewma`                         | numeric          | `float64`         |
| `count`                        | any column       | `uint64`          |
| `sum`                          | signed integer   | `int64`, checked  |
| `sum`                          | unsigned integer | `uint64`, checked |
| `sum`                          | floating         | `float64`         |
| `mean` / `variance` / `stddev` | numeric          | `float64`         |
| `min` / `max`                  | total order      | input type        |
| `covariance` / `correlation`   | numeric pair     | `float64`         |
| `difference`                   | float readouts   | `float64`         |

Aggregates count valid samples — values that are neither null nor NaN;
infinities are numeric samples and count toward `min_periods`. A window with
fewer than `min_periods` valid samples reads null, and a computed NaN stays
observably distinct from that gate. `min` and `max` read a monotonic queue of
valid samples and preserve the input type.

Floating sum and mean use a compensated sliding sum over finite valid samples,
keeping the correction separate from the main sum and dividing only at mean
readout. A window holding both signs of infinity reads NaN for sum and mean;
one sign reads that infinity. A finite window whose compensated sum overflows
reads the corresponding infinity for both sum and mean. Integer sums stay exact
and checked: the slide runs through a wide transient accumulator and narrows
with a checked conversion at readout, so a window whose true sum is
representable never reports a false overflow, while a genuine `int64` or
`uint64` overflow fails the run loudly. Integer mean converts the exact wide
numerator to float64 and divides once at readout.

Variance and standard deviation use shifted compensated sums of deviations and
squared deviations. Any infinity in the window reads NaN after the
`min_periods` and `valid_count − ddof` null gates; a non-positive divisor reads
null before NaN classification. A negative centered moment is clamped to zero;
NaN is never clamped, including NaN from an overflowed `inf − inf` subtraction;
finite inputs can therefore read infinity or NaN when moment arithmetic
overflows.

`covariance` and `correlation` use shifted compensated co-moments over the
pairwise-valid positions — rows where both operands are non-null and non-NaN —
so `min_periods` counts pairwise samples and their divisor is that count minus
`ddof`. Their classification order is the same: the `min_periods` and divisor
null gates come first, then a window holding ±inf on either side reads NaN,
and only a finite window with a zero-variance side reads null for
`correlation` — an infinity window therefore never reads null.

Outputs over the same input column and frame share one accumulator group —
numeric, or one monotonic extrema group per direction for `min` and `max` —
and pair outputs over the same operand pair and frame share one pair group;
`min_periods` and `ddof` are readout parameters, not extra state. Each entity
retains the largest `periods` distance or row-frame size across every output
and, when duration frames are declared, every row inside the widest duration
bound, so mixed row and duration outputs retain by both bounds together. The
same kernel serves both lifecycles. Batch evaluation
orders the complete input canonically and classifies no late rows: every row
is final at end-of-input. Stream evaluation buffers rows until the input
watermark passes each row's closing coordinate — its event time plus the
allowed lateness — then emits the ordered final rows, rejecting the whole
envelope under `error`, dropping each late row and recording metrics under
`drop`, or routing it to `late` under `side_output`. See the
[late-row policy contract](#late-row-policy-contract) for diagnostic routing
and recovery. Duplicate row identities are rejected. Rolling
stream state checkpoints at the aligned epoch cut using the selected writer
layout: layout `7` for supported state-table nodes, layout `5` or `6` for
indicator/MACD nodes that retain the worker path, and legacy columnar layouts
`3` or `4` for other nodes. Legacy columnar state stores projected history,
buffered rows, recurrence state, and any cumulative summaries and processed-row
counts; restore validates the schema and fingerprints before rebuilding the
kernel.
See [symbolic compiler design](compiler.md#native-rolling-state) for
the distinction between declaration versions and checkpoint writer layout.
Rows groups rebuild every `max(window_size, 64)` finalized entity positions.
Duration groups count the same positions with cadence `max(n_prev, 64)`, where
`n_prev` is the group row count after its previous scheduled rebuild (64 before
the first). A rebuild chooses the newest finite sample as the
shift and folds retained finite samples oldest-to-newest. Non-finite floating
state triggers a family-local overflow rebuild, so dispersion overflow cannot
change mean bits. For one ordered row sequence, compensated outputs are
bit-identical across data batch boundaries and `StreamSession` push sequences.

The corner properties are deterministic on every path. Compensated opposite
extremes `{-1e308, +1e308}` have sum and mean zero. The finite window
`{+1e308, +1e308}` reads positive infinity for both sum and mean because its
sum overflows before mean division. Overflowed dispersion reads infinity when
its centered moment is infinite and NaN when the subtraction is undefined;
NaN is not clamped to zero. `min`/`max` order floating samples by the IEEE
total order, so −0.0 and +0.0 are distinguishable extrema — a self-consistent
deterministic choice, not SQL `MIN`/`MAX` semantics, which compare them equal.

## Cross-section statistics

`CrossSectionOperator` evaluates native complete-group rank, percentile,
z-score, demean, mean, regression residual, winsorize, top/bottom selection,
and mean-fill outputs. Its
data-only `CrossSectionSpec` declares
`configuration_version` and `state_layout_version` (both 1 in this release),
a non-null UTC `timestamp[us]` `event_time` column, ordered non-empty
`entity_by` and `sequence_by` keys, an ordered `partition_by` group key —
optional, and empty means one global group per grouping coordinate — an
`ExactTime` or `FixedBucket { width_micros }` grouping (one group per exact
event time, or per UTC `[start, start + width)` bucket with the Unix-epoch
origin flooring toward negative infinity), one `CrossSectionOutputSpec` per
output, `allowed_lateness_micros`, a `LatePolicySpec` of `Error` (envelope
scope), `Drop` (metrics version 1), or stream-only `SideOutput` (metrics and
schema version 1), and the frozen
`CrossSectionValuePolicy` `NanExcludePreserveV1`. A row identity is the
`(event_time, entity_by, sequence_by)` value.

Each output declares `primitive_version` 1, input and output column names, and
`min_samples`; the per-variant rules below define which values are gated when
a group has fewer valid samples. `rank` and `percentile` add `direction`
(`ascending`/`descending`),
`tie_method` (`average`/`min`/`max`), and `null_placement`
(`exclude`/`first`/`last`); `zscore` adds `ddof` of 0 or 1. Rank, percentile,
demean, and z-score produce nullable `float64`: rank is the one-based position
after the tie method, percentile is
`(rank - 1) / (ordered_count - 1)` with a single ordered value reading
exactly `0.5`, demean subtracts the valid-sample mean, and z-score divides
by the standard deviation over the divisor `valid_count − ddof` — null when
the divisor is not positive or the deviation is zero.

`mean` broadcasts the valid-sample mean to every group row. `top_quantile`
and `bottom_quantile` use the average descending or ascending rank divided
by the valid sample size as an inclusive fraction threshold; both return
nullable boolean masks. `residual` uses pairwise-valid dependent and
independent columns, centers both before calculating a least-squares slope,
and scales finite extreme values when centered statistics overflow or
underflow. It returns null for missing pairs or a constant independent sample.
`winsorize` accepts only float32/float64, carries finite `lower` and `upper`
probabilities satisfying `0 <= lower <= upper <= 1`, and clamps to the
Hyndman-Fan type-7 quantiles while preserving the input type. `top` and
`bottom` carry a positive `count` and `include_ties`: they produce nullable
boolean masks over the exact scalar total order, include every boundary tie
when requested, and otherwise use canonical row identity to select exactly
`min(count, valid_count)` rows. `mean_fill` accepts float32/float64, replaces a
null with the complete valid sample's mean when `min_samples` is met, and
preserves valid values, NaN, and the input type. All compatible outputs share
one grouping, sample classification, and measured-value sort per input column.

Under `nan_exclude_preserve_v1`, NaN is excluded from every sample and stays
NaN at its own row, infinity is numeric, and null handling comes only from
`null_placement` or the variant's fixed non-ordering rule: excluded nulls read
null
and leave the ordering, included nulls form one tied class at the requested
end; a null `demean`, `zscore`, or `winsorize` input reads null; top/bottom
map both null and NaN to null; and mean-fill replaces only null. The mean and
deviation classify infinities exactly as the rolling aggregates do: a sample
over one sign of infinity has that infinity as its mean and over both signs
reads NaN, and any infinity in the group makes the variance — and with it
the z-score — NaN. Validation rejects
unknown fields, zero bucket widths, empty keys or output lists, duplicate key
or output names, input-colliding output names, non-numeric input columns,
nullable or floating sequence columns, unsupported key types, and ambiguous
column references. The output schema is the input schema followed by the
declared outputs in declaration order.

One micro-batch is never evidence of completeness. Batch evaluation treats
every group as complete at end-of-input, classifies no late rows, and emits
all groups once, ordered by finality coordinate then group key, with rows
inside a group ordered by `(event_time, entity, sequence)`. Stream
evaluation accumulates groups across envelopes: a group closes when the
input watermark reaches its finality coordinate — the exact event time or
the bucket end, plus the allowed lateness, with equality closing — and emits
once in the same canonical order, releasing its rows and identity index.
End of input flushes every open group once without synthesizing a sentinel
watermark; a repeated end is a no-op and data after end is rejected. A row
whose group has closed is late: the `error` policy rejects the whole
envelope before any state changes, `drop` discards the row and records the
late metrics, and `side_output` routes it to the diagnostic `late` port.
Duplicate row identities are rejected
transactionally — within one envelope across partition groups, and across
envelopes while the identity is still open. Open groups checkpoint at the
aligned epoch cut as an Arrow IPC base segment with state version 1 —
configuration-hash and schema-fingerprint metadata plus bounded inline
manifest fields — and a restored operator reproduces the same ordered
output, watermark frontier, output sequence, and metrics.

The batch and stream lifecycles can use
[columnar cross-section execution](runtime-envelope.md#columnar-cross-section-execution)
for qualifying ordered Arrow input. Both paths use the same output and
checkpoint contracts.

Stream cross-section state defaults to the JSON counter range,
9,007,199,254,740,991 rows and logical bytes, without a smaller implicit budget.
Direct Rust users can set positive row and byte
limits through `CrossSectionOperator::set_state_budget(StateBudget::new(...))`.
Project-created operators use the default; the budget is runtime tuning and
does not change project fingerprints. Charges cover materialized values,
keys, and map overhead. Columnar admission conservatively accounts for pending
rows in the general representation. An envelope that would exceed either
limit fails before any accepted row or late side output is installed, and
restore rejects oversized state. This budget applies to stream state.

## Late-row policy contract

Rolling and cross-section specifications share `LatePolicySpec`.
`Error { scope: LateErrorScope::Envelope }` rejects the complete input envelope
atomically; its serialized form requires `kind: "error"` and `scope: "envelope"`.
`Drop { metrics_version: 1 }` discards late rows and records their metrics.

`SideOutput { metrics_version: 1, schema_version: 1 }` routes late rows to a
required `late` table port alongside `output` in native streaming execution.
The late schema retains input fields and metadata and appends non-null
`_cf_late_*` diagnostics for node, input port, event time, closing time,
watermark, reason, source, sequence, and row index. Input names starting with
`_cf_late_` are reserved for this policy. The generated
[project schema](../../schemas/project-v3.schema.json) defines its version fields.

Batch compilation rejects side output with `unsupported_mode`. Stream graphs
can expose `late` as an output or pass it through built-in single-input
expression/SQL successors. Other successor kinds are rejected with
`temporal_output_unavailable`; diagnostic output has no event-time progress
contract. The runtime forwards neither watermark nor idle messages on `late`
or its derived outputs, while barrier and end-of-input retain FIFO order and
participate in the same checkpoint epochs as normal output.

Native operators prepare the whole input envelope and bounded diagnostic
chunks before emitting. Accepted state, metrics, and independent normal/late
output sequences advance only after successful emission. Failed or cancelled
emission forbids live callback retry; resume from a compatible durable cut.
Side-output checkpoints include a strict `late_output` inline object with
`version: 1`, `schema_version: 1`, and a `uint64` `next_sequence`, including
when no late row has been emitted. Restore validates this object before
installing state and restores the independent late sequence. Missing, null,
malformed, unknown-field, or incompatible objects are rejected with
`CalcFlowError::CheckpointMismatch`; error/drop checkpoints omit the object
and likewise reject one supplied for those policies.

Managed recovery covers both outputs, including empty late epochs and terminal
restart. Delivery remains a per-output contract: exactly-once requires the
normal source, operator, and transactional sink proofs; ordinary sinks can
observe replay duplicates. The [file connector](connectors/file.md) describes
transactional Parquet recovery. Projects use format 3. Managed runner
checkpoints use manifest v4, and the public `CheckpointManifest` uses the v3
transaction format. [Rolling checkpoint writers](#rolling-windows) select the
layout for the compiled operator. Layout 7 can include `late_output` metadata.
Cross-section state uses layout 1.

Python declares paired outputs through
[`with_late_output`](python-api.md#lateoutputs-and-local-late-policy).
The global compilation argument still accepts only `late_policy="error"`
or `"drop"`; the paired declaration selects SideOutput locally.
ASOF and event-window lateness retain their separate operator contracts.
The [streaming guide](streaming-guide.md#route-late-rows) gives the exact
diagnostic schema, closing-coordinate rules, physical binding names, and
resource/recovery boundaries. See the [2026-09 changelog](../../CHANGELOG.md#2026-09)
for Rust source migration requirements.

## Bounded backward ASOF Join

`StreamAsofJoinSpec::new(left, right, tolerance, limits)` takes two validated
`AsofJoinSide` values, an exact microsecond `std::time::Duration`, and positive
whole-operator `AsofStateLimits`. It defaults to `AsofLatePolicy::Error`;
`with_late_policy` selects `Drop`. `StreamAsofJoinOperator::new` takes the node
name, exact left/right `SchemaRef` values, and that spec. Add it through
`PipelineBuilder::add_node` and compile in stream mode.

The operator exposes `spec()` and payload-free `status()` and implements
`StreamOperator` with `checkpoint`, `restore`, and `reset`. Its independent
semantic state version is `3`. Native snapshots require layout and accounting
version `12` and `arrow-columnar-60.2.0` row encoding. Restore rejects
incompatible native snapshots even when their semantic state version is `3`.
`StreamingJob::stream_asof_join_status()`
returns status by node ID. The [ASOF guide](asof-join-guide.md) defines exact
input types, inclusive predecessor selection, dual-watermark finality,
whole-operator budgets, and recovery; [architecture](architecture.md#bounded-backward-asof-join)
explains native state and DataFusion ownership.

## Stream compilation and continuous runtime

`Program::with_datafusion_config` copies a symbolic declaration with the
DataFusion settings used for compilation and project export. It preserves
the declaration fingerprint. The compiled graph incorporates the relevant
configuration in its plan fingerprint.

Use `StreamingRunner::with_options` with `StreamingRunnerOptions` to configure
runtime tuning and managed checkpoints together. If runtime tuning is omitted,
the presence of managed storage enables checkpointing. An explicit runtime
configuration must agree with the storage choice. The native runner launches,
drains, and performs I/O asynchronously.

`PipelineBuilder::compile_stream` produces an immutable
`StreamExecutionPlan`. The plan records stable edges, source and sink binding
slots, stream requirements, and the semantic fingerprint. Pass it to the
crate-root `StreamingRunner` with `SourceBinding`, `SinkBinding`, and
`ManagedCheckpointRuntime` values, or drive an admitted plan from the calling
thread with a [`StreamSession`](#caller-driven-stream-sessions).

A plan compiled from a project that declares static side inputs exposes them
through `StreamExecutionPlan::static_input_ids()` and `static_inputs()`;
`source_binding_ids()` excludes the static names. Supply the immutable
`Batch` values with the additive builder, leaving `StreamingRunner::new`
source-compatible:

```rust
let runner = StreamingRunner::new(plan, sources, sinks, checkpoints)?
    .with_static_inputs(BTreeMap::from([("weights".to_owned(), weights)]))?;
```

`with_static_inputs` copies the mapping and is `#[must_use]`; validation,
latching, and digest computation are deferred to `start`, where they happen
exactly once before any source or operator lifecycle runs. The complete frozen
static-input crate-root export set is `StaticInputSpec`, `StaticInputDigest`,
`StaticMutability`, `STATIC_INPUT_DIGEST_VERSION`, `StaticArraySnapshot`, and
`StaticArrayValues`. `Batch::static_array_snapshot()` provides an owned
snapshot with five read-only accessors. Declarations join the plan fingerprint.
The managed runner manifest records one `StaticInputDigest` per name in
`static_inputs` when the plan supplies static inputs. See
[static inputs](streaming-guide.md#static-inputs) for the full per-job,
digest, and recovery contract.

The source-driven runtime consumes the plan after a whole-job preflight. Each
source, compiled operator, and graph output has a logical task identity.
Eligible operators share a physical driver or run inline in the source task.
See [operator tasks and barrier alignment](runtime-envelope.md#operator-tasks-and-barrier-alignment).
The runner preserves FIFO per ingress and settles sources, operators, sinks,
queues, reservations, drivers, and the reaper on every terminal path. A
job-scoped progress driver owns watermark generation, idle/reactivation,
deterministic timers, and multi-ingress progress.

`WindowSpec` declares fixed UTC tumbling or hopping windows and ordered
aggregates. `TableExpr::window(spec)` and the explicit `CF_TUMBLE` / `CF_HOP`
SQL dialect create a shared window boundary. In batch mode,
`WindowAggregateOperator` uses fresh temporary state and finalizes the complete
input. Its stream lifecycle updates incremental state, classifies late
row-window assignments against the current input watermark, and emits closed
windows in deterministic order. Per-window execution snapshots retained Arrow
IPC deltas in physical layouts 1 and 2. Logical open-window row accounting and
retained accumulator/key byte accounting apply to every aggregate declaration.
Compatible restore continues with bit-identical output and checkpoint bytes. See
[window state and storage](runtime-envelope.md#window-state-and-storage).
Retained accumulators default to the JSON counter range,
9,007,199,254,740,991 windows and logical bytes, without a smaller implicit budget.
A window stops counting once its close
is emitted, with checkpointing enabled or disabled, so the budget bounds open
windows regardless of the checkpoint interval. Rust callers can set a
different limit through
`WindowAggregateOperator::set_state_budget(StateBudget::new(...))` before
adding the operator to a graph. Admission and restore reject state that
exceeds the budget; checkpoint segment copies and process RSS are separate.
The complete
[`windowed_streaming.rs`](../../crates/calc-flow/examples/windowed_streaming.rs)
example wires a source-provided watermark through this operator to a sink.
`StateBackend` opens an exclusive lineage session. `LocalStateBackend`
provides immutable checksum-verified segment publication. The public
`CheckpointManifest` is the strict bounded v3 contract for direct state
transactions. Managed runners and durable sessions use v4 manifests with
their respective `job_kind` values, `runner` and `session`. For runners,
barrier coordination cuts live sources, aligns operator ingresses, stages
operator state, and publishes the manifest last as the durable recovery truth.
Transactional sinks commit only after manifest durability. Recovery restores
mixed ended/live jobs, and terminal checkpoints capture post-`on_end` state
without forwarding a post-end barrier. Exactly-once compatibility is proved
for each requested graph output before lifecycle work; checkpointed
ordinary-sink outputs remain at least once.

Launch failure and cancellation settle source, operator, sink, queue,
progress, state, checkpoint transaction, and reaper ownership. Cleanup
failures and panics remain typed secondary diagnostics and do not replace the
primary outcome.

`StreamingRunner::start(self)` is one-shot and returns the sole
`StreamingJob` owner. The job exposes synchronous status plus async checkpoint,
shutdown, cancel, and wait operations. Public continuous lifecycle failures surface as
`CalcFlowError::Streaming(StreamingError)`. Contained task panics use
`StreamingErrorCategory::TaskPanicked`; internal task IDs and panic messages
never cross the facade.

`edge_channel` accepts an `EdgeBudget` with the fields
`max_rows` and `max_bytes`. For `EdgeBudget::new(R, B)`, envelope count and
charged rows are each independently capped at `R`, while charged bytes are
capped at `B`. Direct callers must choose
`R >= max(required_row_limit, required_simultaneous_messages)`.

## Caller-driven stream sessions

`StreamSession::with_options` accepts `StreamSessionOptions` with runtime
tuning, input watermark policies, and managed storage. Its default constructs
an in-memory session. Set `restore` with managed storage to resume the highest
complete v4 session epoch. A Tokio application calls the synchronous session
on a blocking thread.

The crate-root `StreamSession` executes one compiled `StreamExecutionPlan`
synchronously on the calling thread, with optional managed durable checkpoints.
Each call validates its input, runs the batch and watermark through every
operator in topological order using the runner's per-operator code, and returns
the rows emitted by that call. There are no source, sink, or progress tasks.
The `StreamSession` rustdoc contains a complete doctest that compiles a
rolling-to-projection plan; its central calls are:

```rust
let mut session = StreamSession::new(plan, &StreamRuntimeConfig::default(), BTreeMap::new())?;
let (input, output) = (session.input_ids()[0].to_owned(), session.output_ids()[0].to_owned());
let first = session.push(&input, batch(10, 0, 1.0)?, Some(EventTime::from_micros(10)))?;
assert_eq!(first.batches(&output)[0].num_rows(), 1);
assert!(session.finish()?.is_empty());
```

| Item                                            | Contract                                                                    |
|-------------------------------------------------|-----------------------------------------------------------------------------|
| `StreamSession::new(plan, &config, watermarks)` | Validate the config and admission, consume the plan, prepare every operator |
| `input_ids()` / `output_ids()`                  | Source binding IDs and graph output IDs in plan order                       |
| `push(&input, batch, Option<EventTime>)`        | Run one batch, then an optional watermark; return `SessionOutput`           |
| `advance(&input, EventTime)`                    | Run a watermark without data; an equal watermark is a no-op                 |
| `finish()`                                      | End the input, flush every operator, and finish the session                 |
| `is_failed()`                                   | Whether an error after validation failed the session                        |
| `SessionOutput::batches(output)`                | Batches emitted on one graph output, in emission order; empty when none     |
| `SessionOutput::is_empty()`                     | Whether the call emitted no batch on any output                             |
| `SessionOutput::iter_batches()`                 | Borrow nonempty batch slices in graph output ID order                       |
| `SessionOutput::into_batches()`                 | Materialize an owned `BTreeMap<String, Vec<Batch>>` by graph output ID      |

`watermarks` is a `BTreeMap<String, SessionWatermark>` keyed by the input ID.
`SessionWatermark` is `#[non_exhaustive]`:

- `Explicit` advances only through watermarks passed to `push` or `advance`.
  It is the runtime's source-provided mode and the default for an absent key.
- `Ordered { event_time_column }` requires non-null, nondecreasing event time
  that stays after the current watermark, and advances to
  `max(event_time) - 1 µs` after each push.
- `BoundedOutOfOrderness { event_time_column, max_out_of_orderness }` advances
  to `max(event_time) - max_out_of_orderness` after each push. The delay must be
  positive and representable in nanoseconds.
- `Disabled` never advances and rejects explicit watermarks; results finalize
  at `finish`.

Generated modes use the runtime's generated-watermark arithmetic with no emit
interval or idle timeout, and an explicit watermark combines with the generated
candidate as their maximum. The Python adapter chooses `Ordered` or `Disabled`
when no policy is given; see [session watermarks](streaming-guide.md#session-watermarks).

For graphs that require asynchronous adapters, the session owns one
current-thread Tokio runtime with only the timer driver and blocks the caller on
it. Fully synchronous graphs release their setup runtime before the session
is returned. `push`, `advance`, and `finish` check for a Tokio
runtime context before any work: inside one they return
`CalcFlowError::InvalidArgument` at field `session` with the message
`cannot run inside a Tokio runtime; call it from a blocking thread`. From async
code, run the session on a blocking thread, for example through
`tokio::task::spawn_blocking`. A synchronous call cannot be dropped midway, so
no partial drain survives a call. Dropping a session cancels its job token and
releases every operator; it is safe inside a runtime context.

`StreamSession::new` creates an in-memory session whose job context disables
checkpointing. Use the following methods for durable sessions.

- `StreamSession::new_with_checkpoints(plan, &config, watermarks, checkpoints)`
  starts a fresh lineage in `ManagedCheckpointRuntime` storage. It requires
  `checkpointing = true` and rejects a lineage that already contains a manifest
  rather than appending to it.
- `StreamSession::restore(plan, &config, watermarks, checkpoints)` requires
  `checkpointing = true`, selects the highest complete v4 session epoch, and
  validates `job_kind="session"` and the plan recovery fingerprint before
  restoring state.
- `StreamSession::checkpoint(&mut self) -> Result<Epoch>` requires managed
  storage and an open, non-failed session. On success it synchronously persists
  every operator's opaque snapshot plus the next input sequence and watermark
  progress, publishes the manifest, and returns the completed `Epoch`.
  Checkpoint timing fields do not schedule automatic session captures.

Restore opens no connectors and replays no earlier input or output. The caller
resumes by pushing later batches from the restored sequence and watermark
state. An error after epoch capture begins fails the live session; later calls
are rejected. If manifest publication already completed, that error does not
invalidate the complete epoch, which remains available to `restore`.

`edge_budget` bounds every envelope and the SQL state budgets are applied as
runners apply them. Internal edges have no queue backpressure; see
[caller-driven sessions](runtime-envelope.md#caller-driven-sessions).

`new` admits one dynamic input with no static inputs and no ExactlyOnce output,
feeding `Rolling`, `CrossSection`, `Expression`, `Union`, and native array-sequence
nodes. Rolling and cross-section late side outputs are admitted. Every rejection is
`CalcFlowError::InvalidArgument` and names `StreamingRunner` as the
alternative:

| Rejected at construction                                       | Field                                             |
|----------------------------------------------------------------|---------------------------------------------------|
| Not exactly one dynamic source binding                         | `session.inputs`                                  |
| Static inputs                                                  | `session.static_inputs`                           |
| Unsupported node kind                                          | `session.nodes.<id>`                              |
| Output requesting `DeliveryGuarantee::ExactlyOnce`             | `session.requirements.delivery.<output>`          |
| `watermarks` key other than the input                          | `session.watermarks.<key>`                        |
| Missing or non-timestamp event-time column, or no exact schema | `session.watermarks.<input>.event_time_column`    |
| Zero or unrepresentable `max_out_of_orderness`                 | `session.watermarks.<input>.max_out_of_orderness` |
| Invalid `StreamRuntimeConfig`                                  | The configuration field                           |

Call validation happens before any operator runs; a validation error leaves
the session unchanged:

| Call validation error                                                | Error and field                                       |
|----------------------------------------------------------------------|-------------------------------------------------------|
| Input ID other than the session input                                | `InvalidArgument` at `session.inputs.<input>`         |
| Batch kind or exact schema differs from the input route              | `Compile`, naming `session.inputs.<id>`               |
| Batch above `edge_budget`                                            | `EdgeBudgetExceeded`                                  |
| Regressing watermark, or any watermark under `Disabled`              | `InvalidArgument` at `session.inputs.<id>.watermark`  |
| `Ordered` event time null, decreasing, or at or before the watermark | `InvalidArgument` at `session.inputs.<id>.event_time` |
| Generated-watermark arithmetic failure                               | `InvalidArgument` under `session.watermarks.<id>`     |
| Call on a finished or failed session, or inside Tokio                | `InvalidArgument` at `session`                        |

A pushed batch is stamped like a runner source batch with the binding ID, a
sequence starting at 0, and its original attributes. The sequence, generator
state, and watermark commit only after a successful drain. Any error after
validation fails the session, discards rows emitted earlier in that call, and
makes `is_failed()` return `true`; later calls return `InvalidArgument` at
field `session` with `failed earlier; create a new session`, and calls after
`finish` return `already finished`. Operator panics are contained and returned
as `CalcFlowError::Operator { node_id, message }`, where `message` is
`panicked: ` followed by panic text bounded to 1,024 bytes. Session errors are
ordinary `CalcFlowError` values, like batch execution errors; they are not
projected through the runner's payload-safe `StreamingError`.

## Continuous execution and recovery

The complete checked example is
[`04_continuous_runtime.rs`](../../crates/calc-flow/examples/04_continuous_runtime.rs).
Its central lifecycle is:

```rust
let runner = StreamingRunner::new(
    plan,
    BTreeMap::from([(source_id, SourceBinding::new(source))]),
    BTreeMap::from([(
        output_id,
        vec![SinkBinding::ordinary("archive", sink)?],
    )]),
    ManagedCheckpointRuntime::new(".calc-flow-continuous")?,
)?;
let job = runner.start().await?;
let outcome = job.wait().await;
```

A `StreamSource` declares replay, delivery, schema, watermark, and batch-bound
capabilities, then implements async `open`, `next`, and `close`. An ordinary
`StreamSink` implements async `open`, `write`, and `close`; transactional sinks
also expose epoch commit and recovery. Managed checkpoints bind source cursors,
operator state, and sink evidence to the plan fingerprint.

`SourceBinding::with_watermark_policy` attaches one immutable
`WatermarkPolicy` to a source binding:

| Variant                 | Fields                                                                       | Progress                                    |
|-------------------------|------------------------------------------------------------------------------|---------------------------------------------|
| `SourceProvided`        | none (the default)                                                           | Accepts source-native watermarks            |
| `BoundedOutOfOrderness` | `event_time_column`, `max_out_of_orderness`, `emit_interval`, `idle_timeout` | Generates `max_seen - max_out_of_orderness` |
| `Disabled`              | `idle_timeout`                                                               | No watermark advancement; optional idleness |

For `BoundedOutOfOrderness`, `max_out_of_orderness` and any `idle_timeout` must
be positive. A positive `emit_interval` emits on a phase-anchored runtime timer.
A zero `emit_interval` arms no watermark timer and emits after every data batch
that advances the observed event-time maximum, ordered behind that batch;
durable restore of such a binding arms no watermark deadline.

The managed local backend's crash-durability guarantee applies on Unix;
on Windows, parent directory updates are not synced, so recovery after a
power loss is not guaranteed.

Run the checked examples:

```bash
cargo run -p calc-flow --example expression_pipeline
cargo run -p calc-flow --example 02_sql_join
cargo run -p calc-flow --example 04_continuous_runtime
cargo run -p calc-flow --example windowed_streaming
```

The [complete Rust inventory](../../crates/calc-flow/examples/README.md) includes
counterparts for all 37 numbered Python examples, with connector features and
small stock/account commands.

The [continuous streaming guide](streaming-guide.md) explains cursor,
watermark, window, delivery, checkpoint, and recovery behavior across both
language surfaces.

### Runner checkpoint identity preflight

Build the target `StreamingRunner` with the plan, participant bindings,
runtime configuration, and static inputs you intend to use on startup.
Pass the managed v4 checkpoint root to inspect. Keep that root offline and
stable for the duration of the check.

```rust
let report = runner.preflight_checkpoint("orders-backup").await?;
println!("selected epoch {}", report.epoch.as_u64());
```

The explicit root selects the manifests for inspection. Each retained manifest
must match the plan name, plan and recovery fingerprints, source, operator,
and sink IDs, and static input digests. The report contains the highest
retained epoch, the next epoch number calculated by recovery, and a
`runtime_config_changed` flag. As at startup, compatible runtime tuning can
differ from the saved tuning.

Identity preflight leaves the runner available for startup. It performs
no connector callbacks, acquires no storage lease, and writes no files.
Use `runner.preflight_verified_checkpoint(root).await?` to additionally
verify the objects reachable from that same selected manifest. Its typed report
contains the identity plus the [physical object totals](streaming-guide.md#verify-checkpoint-objects).
Startup still checks operator restore and connector recovery, including whether
the source can resume from the saved cursor.

For offline operator decoding, call the following method on the same
unstarted runner. It includes verified preflight in `report.checkpoint`.

```rust
let report = runner.validate_operator_state("orders-backup").await?;
for (id, status) in report.operators {
    println!("{id} {status:?}");
}
```

`OperatorStateValidation::Passed` covers paged rolling means, snapshot SQL
and native ASOF state that an isolated operator accepted. Check for `Failed`
on incompatible state or budgets and `NotCovered` on opaque rolling state,
ASOF source replay and other unsupported operators.
Unsupported manifest and opaque operator state versions, identity
mismatches, inconsistent terminal progress and object integrity failures
return errors. Object verification streams each referenced file. When the
manifest proves a node exceeds its byte budget, validation skips loading
that node's blocks for decoding.

Dropping the Rust future cannot interrupt a running blocking worker. It may
continue reading and decoding until it finishes and releases the files and
isolated state. Await completion before modifying the offline copy.
The check leaves connector positions and transactions for
[isolated startup](streaming-guide.md#rehearse-a-checkpoint-upgrade).
