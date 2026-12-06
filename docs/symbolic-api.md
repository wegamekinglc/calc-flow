# Expression API

[Documentation](README.md) / 3.3 Expression API

On this page:

- [Declarations and analysis](#symbolic-declarations-and-static-analysis)
- [SQL composition](#sql-composition)
- [Compilation](#symbolic-compilation)
- [Event-time window aggregation](#symbolic-event-time-window-aggregation)
- [Bounded stream joins](#symbolic-bounded-stream-joins)
- [Bounded backward ASOF Join](#symbolic-bounded-backward-asof-join)
- [RSI and ATR calculations](#rsi-and-atr-calculations)
- [MACD components](#macd-components)
- [Native array compilation](#native-array-compilation)
- [Matrix compilation](#symbolic-matrix-compilation)

## Symbolic declarations and static analysis

For end-to-end batch, continuous, recovery, static NumPy/JAX matrix, and
performance workflows, see the
[expression workflow guide](symbolic-workflows.md).

Use `import calc_flow as cf` for typed immutable expressions and reusable
programs.
`cf.compute` derives a declaration from Arrow schema and returns an Arrow table;
`TableExpr.collect` and `Program.collect` execute reusable declarations.
`sql` and `pipe` compose those declarations, and `stream` exposes their owned
native execution as async results. Declarations hold no live data, and there
is no Python row evaluator or formula parser. The implementation and re-exported
expression objects live under `calc_flow.symbolic`.

Start with [batch calculations](batch-guide.md); the
[Python reference](python-api.md#compute-arrow-data) defines convenience execution,
async ownership, SQL/streaming contracts, and schema/name restrictions.

The declaration catalog is intentionally wider than the implemented project
lowerers. Use this availability matrix when constructing user-facing formula
editors or validating stored declarations:

| Domain                    | Construct/analyze | Batch/stream compile         | Current lowering boundary                                             |
|---------------------------|-------------------|------------------------------|-----------------------------------------------------------------------|
| row-local columns         | yes               | yes                          | portable scalar types and the documented SQL allowlist                |
| SQL table stages          | yes               | yes; see SQL composition     | stream: one alias or exact-schema UNION ALL; native SELECT/CTE schema |
| rolling `ts`              | yes               | yes                          | source/alias/row-local operands and earlier rolling results           |
| cross-section `cs`        | yes               | yes                          | staged values; event time and partitions resolve to inputs or aliases |
| bounded event-time joins  | yes               | batch and stream             | independent/nested native joins with proved post-join ordering        |
| backward ASOF joins       | yes               | batch and stream             | strict final left preservation; typed identity and bounded state      |
| NumPy/JAX matrix          | yes               | exact supported shape        | one static `weights` parameter and one allowlisted matmul             |
| event `window`            | yes               | batch/stream with aggregates | fixed UTC tumbling/hopping; stateless table work on either side       |
| native table-array bridge | yes               | batch and stream             | row-preserving work; at most one static-RHS matmul per table stage    |
| native array outputs      | yes               | batch only                   | array/table roots in batch; `ArrayExpr.session` for one sequence      |
| NumPy/JAX array outputs   | yes               | no                           | use the existing supported table attachment                           |

`Program.analyze` reports `unsupported_type` for stateful operands outside
the current materialization boundary, so a clean analysis does not advertise
an expression that the lowerer will reject for that reason.

With the orders `data` from the [batch guide](batch-guide.md), declare reusable
logical outputs:

```python
t = cf.table_input("orders", schema=data.schema)
gross = t["quantity"] * t["unit_price"]
program = cf.Program(
    "orders",
    mode="batch",
    outputs={
        "totals": t.select("order_id", gross=gross),
        "quantities": t.select("order_id", "quantity"),
    },
)
tables = program.collect({"orders": data})
assert list(tables) == ["totals", "quantities"]
assert tables["totals"]["gross"].to_pylist() == [30, 12, 40]
```

`table_input` declares one named table input with an exact ordered schema — a
`pyarrow.Schema` or a sequence of `Field` values, never a schema mapping.
The Arrow form preserves supported types, field nullability, and order;
`event_time`, `entity_by`, and `sequence_by` declare the ordering facts of a temporal input. Selecting
`quotes["x"]` builds a `ColumnExpr`; arithmetic, comparison, and boolean
composition build immutable expression nodes whose canonical v1 digests are
stable across processes. Public comparisons build symbolic expressions:
converting an expression to `bool` fails, and `identical()` is the structural
identity check.

`TableExpr.with_columns(features=None, /, **named)` appends an ordered mapping,
keyword expressions, or a `FeatureSet`. Existing columns cannot be replaced;
names must be unique. `select(*columns, **named)` projects literal names then
named expressions, following the same append-only rule. `filter(predicate)`
composes a row selection. A `FeatureSet` remains an ordered immutable set of
uniquely named expressions, with `with_feature` to append one.
The `row`, `ts`, `cs`, `table`, `linalg`, and `window` namespaces expose
row-local functions, rolling frames (`rows`/`duration`), cross-section groups
(`exact_time`/`event_time_bucket`), table bridges, and matrix work.

A `Program` declares uniquely named inputs (`table_input`, native `array_input`
or `parameter` values) and outputs (tables or arrays) in declaration order.
Construction requires a lifecycle. Pass `mode="batch"` or `mode="stream"`;
the legacy `engine` selector is an exclusive alias. Copies returned by
`with_input` and `output` preserve the mode. Outputs accept a
mapping or tuple-pair sequence. Omitting `inputs` discovers reachable roots;
explicit inputs, including an empty sequence, are honored. Its `fingerprint`
is the runtime-independent `calc_flow.symbolic.declaration.v1` program
fingerprint over every unique node reachable from a declared input or output;
it does not depend on construction history and is stable across conforming
implementations. Duplicate declared names fail at construction with stable
paths such as `inputs.quotes: duplicate_name`. An input referenced by an
output but missing from `inputs` is reported during analysis as an issue
rooted at `inputs.<name>`.

`Program.analyze(runtime=None, /, *, mode=None)` and
`Program.explain(runtime=None, /, *, mode=None)` select a default `Runtime`
when omitted. Analysis defaults to the Program's mode. An explicit mode
selects diagnostic analysis for that lifecycle. Pass the registered runtime
for providers.
Both consume one immutable capability snapshot and record its session and
revision. From the
declaration graph alone — no data object, source, sink, or runner is accepted —
the analysis proves:

- value types, proving only what the capability snapshot proves: identical
  operand types, the safe float32/float64 Array API promotion, the frozen
  rolling/cross-section output-type table, and exact field resolution;
  unsupported row-local cross-type arithmetic needs an explicit `row.cast`;
  native array dtype and shape come from Rust's descriptor-only IR query;
- domains and row lineages, rejecting cross-input lineage mixing;
- symbolic dimensions through `linalg.from_columns` and `linalg.matmul`,
  retaining the row axis of a table-derived array;
- attachment compatibility for `table.attach_columns`;
- state requirements per output, rendered by `explain` as
  `state cross_section, duration(60000000)`-style facts; and
- stream safety: temporal and cross-section inputs need an event-time column
  with entity and sequence keys; event windows require an exact supported
  timestamp field without that ordering metadata. A native array output in a
  stream-mode Program reports `unsupported_mode`. Use `ArrayExpr.collect_array`
  for batch results. For ordered pushes, open a
  [native array session](python-api.md#native-array-sessions) on a supported sequence.
  Existing NumPy/JAX stream-mode array outputs carrying row-axis lineage are
  reported as unbounded state.

`analyze` returns an immutable `AnalysisResult` carrying `mode`,
`program_fingerprint`, `capability_session_id`, `capability_revision`, and an
`issues` tuple; each finding is an immutable `AnalysisIssue` with a stable
`path`, `code`, and `message`. Paths start at a named program output or input —
for example `outputs.signals.score`, `outputs.scores.matmul.right.shape[0]`,
`inputs.quotes.sequence_by[0]`, and `static_inputs.weights`. Analysis is
deterministic: it never mutates a declaration node, and repeated runs return
equal results. For programs supported by lowering, `explain` also reports the
physical CSE, rolling, cross-section, event-window, and array-fusion stage
counts. Its cost section states bounded rolling rows or durations,
cross-section group bounds, bounded stream-join row/byte/match limits, retained fixed/variable-width
columns, explicit table-to-dense and host-to-device copy boundaries,
static-weight bytes when known, and provider calls per micro-batch. These are
compile-time estimates and shape facts;
runtime resident-memory and measured copy metrics remain authoritative. The
report never contains row payloads, static values, secrets, callable
representations, or object addresses. The frozen analysis vocabulary is
`capability_mismatch`, `duplicate_name`, `invalid_literal`,
`ordering_required`, `schema_mismatch`, `unbounded_state`,
`unknown_primitive_version`, `unresolved_type`, `unsupported_mode`, and
`unsupported_type`; construction errors raise `ValueError` or `TypeError`
with the same path grammar. `explain` renders the same facts as a deterministic
multi-line report.

## SQL composition

`cf.sql(query, /, **tables)` declares a lazy `TableExpr` using explicit alias
names. `TableExpr.sql(query, /)` binds that table as `input`. Both accept one
read-only native `SELECT` or CTE. The query's field names, types, and nullability
come from native schema planning without execution; duplicate result column
names are rejected. Input aliases are portable identifiers, not caller-global
lookups or data frames hidden inside the declaration.

`Expr.pipe(function, /, *args, **kwargs)` passes its expression as the first
argument and invokes the synchronous function once during construction. It
preserves the function's return type, including a Program or column expression.
It adds no execution-time UDF, stage framework, or serialized callable.

Expressions, SQL, and downstream row-local calculations lower to one native
DAG. Shared roots and stateful upstream declarations fan out from their native
state owners. The compiler does not collect intermediate tables or rebuild
Python declarations for each source batch.

SQL has a distinct row lineage and clears entity, event-time, and sequence
ordering facts. Row-local projections, filters, and arithmetic after SQL are
supported. Rolling calculations can feed SQL; temporal expressions directly
after SQL can fail the missing-ordering check. An `ORDER BY` inside SQL does not
establish symbolic temporal ordering. A deterministic single-input row-local
SQL stage can feed a fixed UTC event window when it preserves the time column
or renames it. A native table-rooted ArrayExpr may collect its array result after
SQL with `collect_array`, using explicit native provider registration.
`Program.collect` still returns tables; mixed table/array Program results and
NumPy/JAX standalone outputs remain unsupported.

Batch SQL can join multiple aliases. Append stream SQL accepts one alias or the
exact-schema [UNION ALL subset](relational-frontends.md#same-schema-union).
Other multi-alias append SQL is rejected before any source opens, even if
aliases share a root. Stream SQL with an
ordinary aggregate or `GROUP BY` emits the full cumulative result after every
batch by default. Eligible queries, including admitted grouped ordered
`LAST_VALUE`, update compact state; unsupported aggregate shapes rerun over
retained input. There is no fixed SQL state cap by default. `sql_state_budget`
limits cumulative accepted input; `sql_compact_state_budget` requires compact
execution and limits each aggregate node's live groups and owned bytes.

`cf.changelog_sql(query, /, **tables)` and `TableExpr.changelog_sql(query, /)`
explicitly select retract/upsert output for one compact single-alias stream
aggregate. The result appends non-null Utf8 `_cf_op` to the projected fields.
Every `GROUP BY` expression must remain visible exactly once in the projection,
and outer `ORDER BY`/`LIMIT` is rejected. See
[changelog aggregate output](streaming-guide.md#changelog-aggregate-output)
for the diff, ordering and recovery contract.

Other SQL stays batch-local. In default mode, `ORDER BY` and `LIMIT` apply to
the current snapshot; SQL window functions alone remain batch-local. Default
aggregate snapshots repeat unchanged groups, so downstream operators receive
them as new rows. See
[SQL stream boundaries](streaming-guide.md#stream-ownership-and-sql-boundaries)
for admission, ordering, budget and recovery contracts. Native rolling, event
windows, and bounded stream joins have their separately declared cross-batch
semantics. Use
[SQL composition](../examples/32_sql_expression_pipeline.py),
[named SQL inputs](../examples/02_sql_join.py), and the
[rolling-to-SQL stream](../examples/33_streaming_pipeline.py) as executable examples.
The [batch and stream example](../examples/29_sql_stream_switch.py) executes
the same SQL declaration through two separately selected `Program` instances.

For full replacement relations, `cf.snapshot_sql(query, **tables)` is a separate
stream-only declaration supporting multiple aliases and fixed Arrow schemas.
It waits for every alias to initialize, then emits the complete latest-available
result after each replacement. Outputs currently connect directly to sinks.
See [snapshot SQL](streaming-guide.md#complete-replacement-snapshot-sql) for
empty/EOF behavior, whole-message budgets, source restrictions and recovery.

## Symbolic compilation

`Program.compile_batch(runtime=None, /, *, options=None, portability=None)` and
`Program.compile_stream(runtime=None, /, *, options=None, allowed_lateness_micros=0,
late_policy="error", portability=None)` lower a program to the
existing execution plans. Batch compilation requires `mode="batch"`; stream
compilation requires `mode="stream"`. Legacy `engine="sql"|"streaming"` is an
exclusive construction alias. Project export follows the selected lifecycle
and rejects a conflicting explicit mode. `for_mode` copies declarations into
an independent wrapper for another lifecycle. Pass
[`RunOptions`](python-api.md#run-options) to set DataFusion configuration
or a portability request at compilation.
Use a [portability request](query-history-portability.md) to require a proved
batch and stream comparison before compilation.
Compilation is declaration processing only. On a preparation-cache miss, it
captures one immutable capability snapshot and lowers one strict project-v3
document. Native compilation performs final port, kind, schema,
topology, and fingerprint validation. No data object, source, sink, or runner
is accepted, and no symbolic Python runs while a compiled plan executes.

Row-local declarations — literals, fields, arithmetic, comparison, boolean
composition, `where`, `coalesce`, `log`/`exp`/`sqrt`/`abs`/`clip`/`cast`,
`sign`/`isnan`/`maximum`/`minimum`/`pow`, inverse trigonometric functions,
`norminv`, `ceil`/`floor`/`round`, and the
`table.project`/`table.filter`/`with_columns` table operations — fuse into
one `expression` node per program output; a `where`/filter predicate becomes
the node's `WHERE` clause. Structurally identical non-trivial subexpressions
referenced at least twice are computed exactly once: they materialize as
`__cf_cse_N` columns in deterministic tier nodes (`<output>__cf_cse_<k>`)
ahead of the fused node, so a 20-output `FeatureSet` with no shared
subexpressions compiles to a single fused node. Node IDs and the plan
fingerprint are deterministic, and the lowered project carries strict JSON
only.

`log`, `exp`, and `sqrt` compute floating inputs as `float64`; `clip`
preserves its floating input type. Lowering inserts explicit conversions for
`float32` expressions so native results match the analyzed schema, including
at an event-window boundary. Unsigned column negation is rejected during
analysis; use `row.cast` to select a supported signed or floating type first.
`row.maximum` and `row.minimum` skip null and NaN operands and return
`float64`; `row.isnan` distinguishes NaN from Arrow null. `row.norminv`
approximates the standard normal quantile for probabilities strictly between
zero and one and returns null outside that interval. Inverse trigonometric,
`ceil`, `floor`, and `round` inputs are promoted to `float64`.

Optimization runs over the complete program after analysis. Identical,
connected pure expression materializations are emitted once and fan out to
each consumer. Output branches over the same input and prefilter share one
rolling operator, including its history and partition index; branches over
the same upstream, partition keys, and exact-time or fixed-bucket finality
share one cross-section grouping/sort stage. A different prefilter, grouping,
bucket width, or upstream state stage is a hard materialization boundary, so
the optimizer does not move a filter across temporal, cross-section, or
event-window finality. Table/array and backend transitions remain explicit
boundaries. NumPy/JAX fuse their allowlisted array expression into one provider
call per accepted micro-batch. Native ArrayExpr lowers into Rust IR segments
through the same table/SQL graph; at most one matmul occurs in each native IR.

Explicit compilation on a supplied `Runtime` uses its bounded expression
compile cache. Convenience `compute`/`collect` execution creates a fresh plan
every time and neither reuses nor resets the caller's cached batch plans.
Convenience `stream` also compiles a fresh owning plan for its one native job;
state persists inside that job until termination.
`Program.to_project` exports the same lowered data-only graph for persistence.

Each `Runtime` keeps a bounded, runtime-scoped symbolic compile cache.
The deterministic key contains the program fingerprint, batch/stream mode,
stream lateness policy, and exact input declaration bytes (including schemas).
Runtime ownership scopes the cache to its session, and successful registrations
invalidate its entries. A cache miss keeps capability analysis, lowering, and
native compilation under the same registration lock. A hit skips repeated
analysis and capability reconstruction. Python object identity is never a key
input. Batch compilation returns the cached immutable plan for the same key.
Stream compilation caches
the immutable project JSON after successful native compilation and returns a
fresh owning native plan on every call: a `StreamingRunner` consumes its plan.
Compile again and create fresh bindings and a runner for each job or restart.
Native `collect_array` also captures fresh bindings and compiles a fresh finite
plan; its cached template contains no payloads. Its key includes normalized
`array_options`, whose limits bound each native IR execution, not total memory
for the whole graph. Descriptor-only Rust query results share the existing
runtime registration generation and bounded compile cache.
Any successful provider, stream-lifecycle, or UDF registration invalidates
that runtime's entries. Cache facts do not promise a measured compile speedup.

### Logical names and physical bindings

Plan endpoints use the port name when it is unique, such as `input` or
`output`; repeated port names are qualified as `<node>.input` or
`<node>.output`. Batches supplied at explicit plan execution must match the
declared input schema exactly.

Relational DAGs and ordinary batch fan-out graphs materialize source nodes.
Both reserve output and planned physical node IDs, including intermediate
rolling, cross-section, materialization, and prefilter stages. A source keeps
its declared input name unless it is in that reservation set. On a collision,
lowering tries `cf_source_<digest16>`, where `digest16` is the first 16 hexadecimal characters
of the source declaration's digest. If occupied, it tries suffixes `_1`, `_2`,
and so on until the ID is free. Each candidate is checked against that
reservation set, all reachable logical input names, and source IDs already
allocated in program input order. Distinct logical sources retain distinct
physical source nodes even when their schemas match. Unused declared inputs
do not reserve source IDs.

`Program.collect` and `Program.stream` accept logical declaration names and
translate them to physical bindings, including these fallback IDs. Collection
returns tables by logical output name; Program streams yield named events.
Legal logical inputs do not need renaming to avoid a generated fallback ID.
`Program.to_project` and project reload retain physical graph names; Python
logical aliases are not serialized. When constructing an explicit
`StreamingRunner`, read `plan.source_binding_ids` and `plan.sink_binding_ids`
from the compiled plan.

Source allocation is deterministic for the same declarations and input order.
An available declared name or unsuffixed fallback is retained. Checkpoint
recovery requires a matching plan fingerprint and source, operator, and sink
ID sets, together with the native state compatibility checks. Logical aliases
do not migrate checkpoint identities; see
[managed recovery](streaming-guide.md#checkpoints-and-recovery).

## Symbolic event-time window aggregation

`window.tumbling(value, /, *, event_time, size_micros, group_by=(),
aggregates=None)` and `window.hopping(value, /, *, event_time, size_micros,
slide_micros, group_by=(), aggregates=None)` declare fixed UTC event windows.
Pass a non-empty sequence of immutable `WindowAggregate(function, column,
output)` values to execute them with `Program.compile_stream(runtime)` or
`Program(mode="batch", ...).compile_batch(runtime)`. Finite execution finalizes
the complete input and retains no state between executions. The explicit
`CF_TUMBLE` / `CF_HOP` SQL dialect lowers to the same native operator; see
[the shared window contract](relational-frontends.md#fixed-utc-event-windows).
The helpers `window.count`, `window.sum`, `window.min`, `window.max`, and
`window.avg` each accept a positional column name and a required keyword-only
`output` name. All three declaration fields are non-empty strings; `function`
is one of those five exact names. Declarations contain no expressions,
callables, SQL, or live data. Compute a row-local value with `with_columns`
before the window, then aggregate its named column.

`count(column)` counts non-null values and always requires a column; there is
no `count(*)` helper. Choose a non-null trade ID to count every trade.
`avg` is the ordinary arithmetic mean. It does not weight prices by volume.
Run the [minute aggregation example](../examples/36_symbolic_event_window.py)
for grouped count, volume, low, high, and average price with explicit source
watermarks.

The aggregate and grouping sequences are copied immediately and retain their
declaration order. Aggregate output names must be unique and must not collide
with a grouping key, `window_start`, or `window_end`. Grouping keys must also
be unique and cannot use those two reserved names. Multiple aggregates over
the same input column may use distinct output names; an output may reuse an
ordinary input column name that is absent from the result.

A non-empty `aggregates` sequence constructs `window_tumbling@2` or
`window_hopping@2`. Omitting it or passing `None` constructs the
declaration-only `@1` form with its stable canonical bytes and digest;
compilation rejects that form with `unknown_primitive_version`. An explicit
empty sequence is rejected with `invalid_literal`. Mappings, sets,
generators, strings, and sequences containing other value types are rejected.
The following execution rules apply to the aggregate-bearing `@2` forms.

### Schema and geometry

The input is a table with an exact ordered schema. `event_time` names a
`timestamp[ms]`, `timestamp[us]`, or `timestamp[us, UTC]` field. Naive
timestamps use the native UTC coordinate, and null timestamps are allowed.
Event windows do not require `entity_by`, `sequence_by`, or a non-null time
declaration. The time field must pass through from an input unchanged or via a
pure rename; time arithmetic, truncation, or casts that change its coordinate
are rejected because they do not preserve the source watermark coordinate.

Grouping keys and `min`/`max` inputs accept `bool`, signed and unsigned
8/16/32/64-bit integers, `float32`, `float64`, `string`, `large_string`,
`date32`, `date64`, `timestamp[us]`, and `timestamp[us, UTC]`.
Numeric aggregates accept those integer and floating types. `count` accepts
any currently supported portable symbolic field type representable in
project-v3, including `timestamp[ms]` and time fields. Those additional types
do not become valid grouping or `min`/`max` inputs.

| Output                         | Arrow type                   | Nullable         |
|--------------------------------|------------------------------|------------------|
| `window_start`, `window_end`   | `timestamp[us, UTC]`         | false            |
| Grouping key                   | Preserved input field type   | Input nullable   |
| `count`                        | `uint64`                     | false            |
| Signed integer `sum`           | `int64`                      | true             |
| Unsigned integer `sum`         | `uint64`                     | true             |
| Floating `sum`, every `avg`    | `float64`                    | true             |
| `min`, `max`                   | Preserved input field type   | true             |

Output columns are exactly `window_start`, `window_end`, grouping keys in
declaration order, then aggregate outputs in declaration order. Raw input
columns, sequence keys, and internal helper columns are not appended.

For stateless table transformations before or after a window, analysis first
checks declared field names, types, and expression paths. It then confirms
the actual lowered expression stages, including shared-expression stages,
with the native stream schema planner. Names and types must match the frozen
declarations; nullability comes from the native result. This includes the
effects of DataFusion's CASE and boolean simplifications. Grouping keys
preserve the exact window-input field nullability; the window's aggregate
outputs retain the rules in the table above.

Schema confirmation uses the native column-projection path when applicable
and otherwise plans against an empty table with the declared Arrow schema.
It opens no source, processes no user rows, and executes no registered UDF.
Planning failures or incompatible names/types reject analysis before a job
starts. Each `Runtime` separately caches up to 128 successfully planned
immutable Arrow schemas, clearing them with its compile cache on successful
registration changes.

`size_micros` and `slide_micros` are exact positive Python integers no greater
than `2**64 - 1`; booleans, floats, strings, and durations are not accepted.
Hopping requires `size_micros % slide_micros == 0` and an overlap
`size_micros // slide_micros` from 1 through 1024. Geometry is anchored at the
Unix epoch with half-open intervals `[start, end)`. Event-time overflow that
depends on row values is checked by the native runtime.

### Final output, composition, and recovery

Each unique complete declaration lowers to one native
`WindowAggregateOperator` through the existing project-v3 `window` spec.
Identity includes the input graph, time field, geometry, ordered grouping
keys, and ordered aggregates with their output names. Identical declarations
share one physical window state across branches. Different aggregate lists,
ordering, or upstream filters create different state owners.

Data arrivals accumulate native state without early output. A watermark
closes windows whose end is less than or equal to it; end-of-input flushes the
remaining windows. Null-time rows are dropped and counted in native metrics.
An assignment is late when its end is less than or equal to the current input
watermark. Hopping drops only the closed assignments, so one row can still
contribute to other open windows. Empty windows produce no rows. Within an
existing group, all-null aggregate inputs produce zero for `count` and null
for the other functions. Each close sorts rows by window start, window end,
and the native stable group-key encoding, retaining native null, NaN,
signed-zero, overflow, metrics, and chunking semantics.

Each dependency path through a window supports stateless `table.project`,
`table.filter`, `with_columns`, and row-local expressions before and after
one window. Window results have a distinct row origin; they cannot mix with
raw input columns or arrays by position. Deterministic single-input row-local
SQL can feed a window when its time column passes through or is purely renamed. The compiler rejects rolling,
cross-section, joins, another event window, array/matrix attachment, external
stateful providers, and cross-row reductions on that path. Independent
windows and unrelated legal outputs may coexist in the same `Program`.
Filters retain their declared side of the window finality boundary.

`allowed_lateness_micros` and `late_policy` on `compile_stream` belong to
rolling/cross-section operators. Event windows always apply native late
assignment dropping. A program containing windows but no independent
rolling/cross-section consumer rejects non-default values with
`capability_mismatch` at `<program>.compile_stream.<option>`; the default
`late_policy="error"` does not change window dropping into an error.
`analyze` and `explain` take their existing runtime and mode arguments, and
`explain` describes default compile options. Its window section reports
geometry, aggregates, physical state sharing, layout, finality, and ordering;
active window/group counts depend on runtime data.

Batch finalizes its complete input. Missing or unproven native
`window@1` capability fails with `capability_mismatch`. Invalid declarations
fail before any source opens, with field paths such as
`calc_flow.symbolic.window.hopping.slide_micros` or
`outputs.minute.window_tumbling.aggregates[0].column`; unsupported field
types append `.dtype` to the field path.

The native window owns accumulators, output sequence, and versioned checkpoint
state. Per-window snapshots use physical layouts 1 and 2; compatible restore
preserves subsequent output and checkpoint bits. Bind
sources and sinks through `StreamingRunner` and use `ManagedCheckpointRuntime`
for the existing aligned checkpoint and recovery protocol. Recovering an open
window restores that native state. There is no Python row executor or separate
Python window buffer. See
[window state and storage](runtime-envelope.md#window-state-and-storage).
Session windows, local calendar windows, offsets, early triggers,
update/retraction outputs, custom aggregates, and extra allowed-lateness
semantics are unsupported.

## Symbolic bounded stream joins

`table.stream_join(left, right, /, *, left_keys, right_keys,
left_event_time, right_event_time, bounds, limits, join_type="inner", left_prefix="left",
right_prefix="right", output_entity_by=(), output_event_time=None,
output_sequence_by=())` declares a bounded inner, left semi, or left anti join.
`bounds` is a public `JoinTimeBounds`; `limits` is a public `JoinStateLimits`.
Both key sequences are non-empty and equal in length, and the corresponding
resolved fields must have identical supported Arrow types. Each event-time
name resolves to a non-null `timestamp[us, UTC]` field.

Both inputs must declare `event_time`, non-empty `entity_by`, and non-empty
`sequence_by` ordering facts. Both batch and stream programs can execute
the declaration. An inner join returns all left fields named `{left_prefix}__{name}` in source order, followed by all
right fields named `{right_prefix}__{name}` in source order, with exact type
and nullability preserved.

With `join_type="left_semi"`, each left row appears once when an eligible right
witness exists. With `join_type="left_anti"`, an unmatched left row appears
when the right watermark passes its inclusive upper bound or the right input
ends. Finite execution also finalizes pending rows. Both forms return the
declared left names and types.
When explicit output identity is needed, supply the left join keys, left
event-time column and complete left sequence in their original names. The
identity describes rows without imposing a global arrival order.

Omitting all three output-ordering arguments constructs the
symbolic `stream_join@1` declaration. Supplying any one requires all
three and builds symbolic `stream_join@2`. For inner joins, `output_entity_by` must be the
prefixed left join keys, `output_event_time` must select one prefixed join
event-time field, and `output_sequence_by` must concatenate every prefixed
left and right input sequence key. The metadata is immutable and declarative;
it does not sort rows or create a Python data path.

Programs may contain independent joins, ordered nested joins, outputs
unrelated to a join, and rolling or cross-section state after an ordered join.
Each unique declaration digest shares one physical join node. A joined value
feeding another join or stateful stage without complete valid ordering fails
with `ordering_required`. Projection removes ordering facts when it removes a
named ordering field. Matrix attachment around a join remains unsupported.
Event windows have the separate stateless-path boundary described above and
cannot consume or feed a symbolic join.

Lowering copies every declaration into the existing project-v3 join spec with
no symbolic-only serialized fields. Native watermarks, inclusive time bounds,
state limits, match order, metrics, native checkpoint state and recovery remain
authoritative. A directly compiled single `stream_join@1` root exposes source
binding IDs `left` and `right`; a relational DAG exposes
`<physical-source-id>.input` bindings.
The physical source ID is the declared input name when available, with the
collision handling described under
[logical names and physical bindings](#logical-names-and-physical-bindings).
Single-output plans retain sink binding `output`, while multi-output graphs use
ordinary `<node>.output` names. See
[`12_symbolic_stream_join.py`](../examples/12_symbolic_stream_join.py) for a
segmented two-source execution and the
[`13_symbolic_relational_dag.py`](../examples/13_symbolic_relational_dag.py)
for an ordered nested join.

## Symbolic bounded backward ASOF Join

`table.asof_join` and the equivalent `TableExpr.asof_join` method
create the independent `stream_asof_join@1` primitive. Required `tolerance` and
`AsofStateLimits` settings combine with optional `keys`, `late_policy`, and
`prefixes`; time/sequence metadata is resolved from the operands. The
[ASOF guide](asof-join-guide.md) defines these entry points and exact types.

Each unique declaration digest owns one native ASOF state across outputs.
Analysis verifies that the native capability supports batch and stream and
advertises `group_final_append_only` finality, a stream watermark requirement,
`checkpointed_stateful` support, `state_version=3`, and layout `12`.
Missing or inconsistent evidence fails closed. All ordered side settings,
tolerance, late policy, prefixes, and limits participate in identity. Output
ordering derives from the left side, and every right field is nullable.

Supported paths include row-local inputs, shared fan-out, independent and
chained ASOF nodes, mixed inner/ASOF joins with complete valid ordering,
post-ASOF rolling/cross-section, and single-alias stream SQL after ASOF.
SQL into ASOF, event-window/ASOF chains, and matrix attachment around ASOF are
rejected; unrelated legal branches and independent windows may coexist.
Optimization cannot move a filter across the ASOF finality boundary or change
its candidate set. See the [composition matrix](asof-join-guide.md#composition-and-explanation).

`Program.explain(mode="stream")` shows resolved selection/ordering, strict
watermark closure, limits, frontier lag, and state ownership. `compile_stream`
lateness settings apply to rolling and cross-section stages. ASOF uses its own
spec's late policy. Finite plans consume both complete inputs in fresh state
within the declared row and byte limits. They finalize at input exhaustion
without watermarks or checkpoint recovery. See
[complete finite inputs and SQL](asof-join-guide.md#complete-finite-inputs-and-sql).

## RSI and ATR calculations

`ts.rsi(value, period=n)` and `ts.atr(high, low, close, period=n)` declare
nullable float64 columns using Wilder transitions. Period is mandatory and
must be an exact positive u64; Boolean, fractional and out-of-range arguments
fail before declaration. Operands must have float32/float64 types; ATR permits
mixed floating columns. Use `row.cast` for an explicit integer conversion.

Both batch and stream calculations require declared `entity_by`,
`event_time` and `sequence_by`, with valid non-null ordering fields. Every
operand must refer to the same row set. Separately constructed equivalent
declarations are accepted; columns from differently filtered tables are
rejected even if their schemas and row counts match. Referenced column
definitions must also match those available on the actual evaluation table.
An absent derived alias or another definition of the same alias fails with
`schema_mismatch`. Materialize the intended column on that table or build the
expression from its own column references. These checks cover the whole
expression containing RSI/ATR, including surrounding row-local arithmetic.
Consumed derived definitions on both the reference source and actual target
are recursively checked at their own evaluation stages. Identical expression
tags alone do not establish that their dependency columns have the same
meaning. A valid derive-then-filter calculation retains its original meaning.
Row-local inputs and derived columns are materialized before the stateful stage.

```python
features = quotes.with_columns(
    rsi=cf.ts.rsi(quotes["close"], period=14),
    atr=cf.ts.atr(quotes["high"], quotes["low"], quotes["close"], period=14),
)
```

Each entity warms up independently. Missing/NaN inputs reset its current
segment; a complete segment first emits at index `period`. Finite input
differences must remain representable, and valid infinity fails before
publishing a prepared result. See the [native numerical
semantics](python-api.md#native-arrays) for eager use, zero rules and the
specified float64 underflow result.

These primitives use rolling `primitive_version=1` and declaration layout 5.
Pure indicator stages and stages combining indicators with Float64 Rows numeric
outputs persist layout-7 state-table recurrence columns. Stages mixing
indicators with other rolling families retain the legacy layout-5 resource path
until those families migrate. Old-only declarations retain their existing
layout selection and semantics. Python adds no rolling-budget option. Existing
`ts.ema` and `ts.macd` retain their declarations and numerical contracts.

## MACD components

`ts.macd_components(value, fast_span=12, slow_span=26, signal_span=9,
min_periods=1, signal_min_periods=1)` returns
`calc_flow.MacdOutputs[ColumnExpr]`. Its frozen `line`, `signal` and `histogram`
fields are ordinary immutable column expressions. All five parameters must
be exact positive u64 values; the fast span must be less than the slow span.
Minima are not capped by spans. The existing `ts.macd` keeps its original
fast-minus-slow declaration and numerical semantics.

Table inputs accept signed and unsigned 8–64-bit integers and float32/float64,
with the existing conversion to float64, including integer rounding. Boolean
and decimal inputs are rejected. RSI/ATR remain floating-only. Both batch and
stream declarations require entity, event-time and sequence ordering. The
whole expression, including arithmetic outside a component reference, must
use the actual evaluation table's row set and matching referenced column
definitions. Consumed source and target definitions are checked recursively
at their own evaluation boundaries. Materialize the desired column or use
references from the actual target table to resolve a mismatch.

```python
parts = cf.ts.macd_components(quotes["close"], signal_span=9)
result = quotes.with_columns(
    macd_line=parts.line,
    macd_signal=parts.signal,
    macd_histogram=parts.histogram,
)
```

Component selection and output aliases do not create separate state owners.
Matching input meaning, ordering, all five parameters and numerical version
identify one MACD owner across a Program's named outputs, before branches
fork. Only consumed columns are emitted; all three recurrences remain active
when only histogram or line is consumed. An unused container creates no live
state. The declaration uses `macd_component@1` with a `line`, `signal` or
`histogram` selector, and a stage containing MACD selects declaration layout 6;
RSI/ATR-only stages retain declaration layout 5. Supported indicator/numeric
stages persist layout-7 recurrence columns, and explanation reports their typed
scan or indicator groups without a general-path fallback.

When components are consumed on both sides of a native array attachment or a
projection, the compiler forwards private component columns through proven
row-preserving stages. Those columns are included in physical schemas and
removed from every logical output. Different filtered row sets retain separate
owners; SQL receives only its declared input columns. An upstream stateful
calculation and filter finish before a MACD over that filtered table begins.

`with_late_output` treats the component group as one stateful stage and keeps
its existing-column operand and upstream-stage restrictions. Its local lateness
and side-output policy form a separate owner context from ordinary branches.
Main and late
results retain their existing Table return types and owned stream lifecycle.

## Native array compilation

Explicit `calc_flow.array.register_native(runtime)` installs the native array
batch factory, row-preserving table bridge and stateful sequence factory
atomically. Native `array_input` and static array parameters contain descriptors only. A single
ArrayExpr result may depend on native arrays, table/SQL roots and static
parameters together; `collect_array` returns one NativeArray. Table collection
and `compute` retain their Arrow table result contract. See
[native declarations and collection](python-api.md#native-arrayexpr-declarations-and-collection)
for input types, operations and limits.

The table selected by `from_columns` must be the same TableExpr node passed to
`attach_columns`; matching row facts, schemas or lengths do not establish this
identity. Reuse a filtered/projected table for both operations.

The native table bridge accepts homogeneous native columns, nullable until an
operation such as matmul rejects nulls. It permits row-preserving elementwise
work, a single matmul with an arbitrarily named direct static RHS, and rank-two
axis-one reductions. A vector attaches as one column. Rank-two transpose,
full/axis-zero reduction and unproved reshape erase the row origin; restoring
the shape or matching row counts cannot restore it. An independent dynamic
array declaration cannot attach by length alone. Non-row-preserving batch work
can execute after a table bridge boundary when collecting an array.

One attachment expression containing two matmuls is unsupported. A caller can
explicitly attach the first result, use `from_columns` on that new TableExpr,
perform the next matmul and attachment, then project final columns. Each table
stage has at most one matmul; no hidden columns are generated automatically.
Independent array collection may lower a matmul chain into separate batch IRs.

Static native parameters accept NativeArray or actual native array Batch values.
Capture one immutable Batch per logical parameter and share it across physical
aliases. The runtime shares validated canonical-body preparation and placement
within one run or job; each physical alias retains its own descriptor checks,
name-dependent digest-v1 hashing and recovery comparison before sources open.
This does not remove per-alias hashing work or introduce a serialized cache key.
NativeArray entries in TableExpr/Program stream mappings bind static parameters.
Use `ArrayExpr.session(runtime=runtime)` to push ordered chunks to one rolling
mean, EWMA or rolling standard deviation declared directly on a native
float32 or float64 vector with `shape=(None,)`. The session lowers to
`native:array_sequence@1` and returns a NativeArray for each push. See
[native array sessions](python-api.md#native-array-sessions) for capture and restore.

## Symbolic matrix compilation

For NumPy/JAX, a single table output shaped as `table.attach_columns(table_value, array,
names=...)` lowers the explicit table/array bridge to the selected
`numpy:symbolic_matrix@1` or `jax:symbolic_matrix@1` provider. The array may
contain `linalg.from_columns`, allowlisted elementwise arithmetic and boolean
operations, finite literals, and exactly one `linalg.matmul`. The static array
parameter named `weights` must occur exactly once in the entire array
expression, as that matmul's direct right operand. The selected column order is
semantic; every `linalg.from_columns` source must be the table being attached,
and the derived array may attach only to that same table node and row lineage.
Rank two, matching matmul inner dimensions, a known positive output width, and
one attached name per result column are proved before lowering. Cross-backend
composition fails closed.

Batch plans bind the table and weights as `input` and `weights`. Stream plans
instead declare `weights` as a project-v3 static array input, so only `input`
is a source binding. The runner latches the caller value before opening a
source, places it into NumPy or JAX once per job, retains that immutable
provider array for every micro-batch, and invokes the fused provider once per
accepted data micro-batch. Output metadata exposes `provider_calls: 1` and
`copy_bytes` entries `table_to_array`, `array_to_table`, and `weights`. The
`weights` entry mirrors `static_placement_bytes`: dtype width multiplied by
logical element count on first placement and zero on cached later
micro-batches. It is logical provider transfer, not peak memory, process RSS,
or the transient internal snapshot clone. Results are row-axis independent and
therefore invariant to source segmentation within the normal NumPy/JAX
floating tolerance.

Selected Arrow columns must be unique, non-null primitive numerics with one
dtype. The provider chooses a lossless common backend dtype with the weights
before staging; float32/float64 promotes to float64. JAX rejects a required
float64 path when x64 is disabled and accepts it when `JAX_ENABLE_X64=true`.
Runtime-dependent schema, null, weight backend/shape, and output row-count
checks happen before attachment and report the failing provider field.

`ts.lag`, `ts.delta`, `ts.ewma` (with identity alias `ts.ema`), `ts.last`,
`ts.average`, and the
rolling aggregates `ts.count`, `ts.sum`, `ts.mean`, `ts.min`, `ts.max`,
`ts.variance`, `ts.stddev`, `ts.covariance`, `ts.correlation`, `ts.argmax`,
`ts.argmin`, `ts.rank`, `ts.quantile`, `ts.unique_count`, and `ts.decay`
lower to one
or more native `rolling` stages per program output, placed ahead of the fused
row-local stages. Rolling requires the input table to declare its `entity_by`,
`event_time`, and `sequence_by` ordering keys, with non-null
`timestamp[us, UTC]` event time; a program missing them fails with
`ordering_required`. A rolling argument may resolve to a plain input column,
a direct or derived row-local alias, a pure row-local expression such as
`ts.lag(row.log(quotes["x"]))`, or an earlier rolling result. The lowerer
schedules nested state as an innermost-first DAG and materializes each distinct
row-local bridge once before its consuming state stage. Single-stage programs
retain the deterministic `<output>__cf_rolling_input` and
`<output>__cf_rolling` identifiers; multi-stage programs number both stage
kinds from one. Thus `ts.mean(ts.delta(quotes["x"]), window=rows(3))` lowers
to two rolling stages, while an RSI composition inserts its positive/negative
row-local projection between the delta and mean stages. `periods` is a
positive integer defaulting to `1`; an aggregate declares `rows(size)` or
`duration(micros)` as its window with `min_periods` (default `1`, capped at
the frame size for `rows` windows only) and — for `variance`, `stddev`,
`covariance`, and `correlation` — `ddof` of `0` or `1` (default `1`), and
construction rejects other values with `ValueError`. Every rolling
occurrence in one output shares its compatible rolling stage: a whole-feature
occurrence keeps its feature name as the output column, while an occurrence
nested inside a larger expression materializes as a deterministically named
internal column that the next state or fused row-local stage references.
Identical multi-stage pipelines across output branches share the same physical
state nodes. A lag, delta, `min`, or `max` column keeps the input column's type; the
remaining aggregate columns take the frozen output type — `uint64` for
`count`, `int64` or `uint64` for an integer `sum`, `float64` otherwise —
and the engine evaluates the frozen window semantics described in the
[Rust runtime reference](rust-api.md).
The direct difference of two `mean`, `variance`, `stddev`, or EWMA expressions
at the same finality boundary lowers as one native `difference` output. Its two
leaf states still participate in ordinary group sharing, but neither leaf is
materialized as a hidden Arrow column; the rolling builder writes only the
nullable `float64` result. This is the path used by dual-SMA spreads and the
fast-minus-slow portion of `ts.macd`.
`ts.ewma(value, span=n, min_periods=m)` instead declares constant exponential
state: `n` and `m` are positive, the first valid value seeds the unadjusted
average exactly, and later valid values apply
`average += 2 / (n + 1) * (value - average)`. Null and NaN inputs leave both
the valid count and average unchanged; infinity participates through ordinary
IEEE arithmetic. The result is nullable `float64`. `ts.macd` defaults to
`fast_span=12` and `slow_span=26`, requires the fast span to be smaller, and
is only the row-local difference of those two EWMA declarations, so ordinary
CSE and native state sharing apply.
`ts.last(value)` is `ts.ewma(value, span=1)` and keeps the latest valid numeric
value. `ts.average(value)` keeps a cumulative valid count and arithmetic mean
per entity without retaining every historical row. Both use declaration state
layout 2. `ts.argmax`/`ts.argmin` return the number of row positions since the
oldest frame extremum; `ts.rank` returns the current value's zero-based
ascending rank with ties taking the first rank. `ts.quantile` divides that
rank by `valid_count - 1` and returns null for a singleton or invalid current
value. `ts.unique_count` counts distinct valid samples. `ts.decay` applies
linearly increasing weights to valid samples, with the newest weighted
highest. The scans treat `-0.0` and `+0.0` as equal for ranking, ties, and
distinct counts. They use the retained row history and remain correct
across input batches and checkpoints. `ts.all_true` and `ts.any_true` reduce
valid truth values over a frame. `ts.count_positive` and `ts.mean_positive`
ignore null and NaN, return zero when a frame has valid nonpositive values but
no positive values, and return null below `min_periods` valid input samples.

`ts.cumulative_sum`, `ts.cumulative_min`, `ts.cumulative_max`, and
`ts.cumulative_variance` compute an unbounded prefix per entity, in the declared
`(event_time, sequence_by...)` order. Each accepts a numeric column or row-local
expression and positive `min_periods=1`; null and NaN samples leave the count
and summary unchanged, including on the current row. Results are null until
the valid count reaches `min_periods`. Empty input emits no rows. Min/max
preserve the input type and its existing extrema ordering (including signed
zero); sum promotes signed/unsigned integers to `int64`/`uint64` with checked
overflow, and floating inputs to `float64` with ordered IEEE addition.
Variance emits `float64` using an online mean/M2 recurrence shifted by the first valid value. Its `ddof` is
`0` or `1` (default `1`); it also returns null while `count <= ddof`. Infinity
counts as valid and makes variance NaN once both count gates pass. Floating
sums and variance can overflow to infinity; these are binary64 calculations,
not arbitrary precision statistics.

```python
features = quotes.with_columns(
    running_high=ts.cumulative_max(quotes["price"]),
    running_low=ts.cumulative_min(quotes["price"]),
    total=ts.cumulative_sum(quotes["price"]),
    population_variance=ts.cumulative_variance(quotes["price"], ddof=0),
)
```

These declarations retain constant summaries per entity, share state across
compatible readouts, and continue across native batches and checkpoints.
Entity cardinality and pending reorder rows still consume the configured
state budget. Supported primitive inputs use typed Arrow transitions and
ordered columnar stream buffering, including compatible mixed stages with
Mean or rolling outputs; other shapes retain the general fallback. Updates
retain constant summaries rather than the prefix or a large rolling frame.

A filter declared below every rolling feature becomes a deterministic
`<output>__cf_prefilter` expression node feeding the rolling node; a filter
declared above them applies after it. The lowered node's frozen spec carries
`configuration_version` 1 and the declared ordering
keys, one entry per rolling output (`kind`, `primitive_version` 1, `input`,
`output`, and `periods`, or `frame`, `min_periods`, and — for the statistical
kinds — `ddof`; the pair kinds carry `left` and `right` in place of `input`;
EWMA carries `span` and `min_periods`), the `allowed_lateness_micros` and `late_policy`
values validated by `compile_stream` — `error` lowers to an envelope-scoped
rejection and `drop` to a metrics-recorded drop — and the
`stateful_numeric_v1` value policy, which preserves a null or NaN current or
referenced value. Batch lowering writes the default lateness values, batch
evaluation classifies no late rows. Cross-section stages consume the same
options; event-window programs apply the option checks described above.
Cumulative sum/min/max/variance require declaration and writer
`state_layout_version` 4, persisting exact summaries and progress. Other
declarations use version 1, or version 2 when they include EWMA/cumulative mean,
and retain writer layout 3. Restore validates the compensated numeric contract
and rejects checkpoints carrying prior rolling-kernel identities instead of
migrating them; see [native rolling state](symbolic-design.md#native-rolling-state).

`cs.rank`, `cs.percentile`, `cs.demean`, `cs.mean`, `cs.zscore`, `cs.winsorize`,
`cs.top`, `cs.bottom`, `cs.top_quantile`, `cs.bottom_quantile`, and
`cs.mean_fill` lower to one shared native
`cross_section` node per compatible grouping, placed ahead of the fused
row-local stages. The measured value may be a source column, alias, row-local
expression, or rolling result; row-local values materialize once immediately
before grouping. Event time and every group column must still resolve to a
source input column or direct alias. Compatible output branches share the
row-local materialization plus native grouping/sort state. They use the same
`ordering_required` key requirement as rolling. A group is declared with
`exact_time(event_time, *, partition_by=())` or
`event_time_bucket(event_time, *, width_micros, partition_by=())`, and every
cross-section occurrence in one output must share one grouping declaration:
the same partition columns and the same grouping shape — exact time, or one
bucket width — or compilation fails with `schema_mismatch` rooted at the
output. `rank` and `percentile` carry `direction` (default `ascending`),
`tie_method` (default `average`), and `null_placement` (default `exclude`);
every primitive carries `min_samples` (default `1`, except `residual` defaults
to `2`), and `zscore` adds `ddof`
of `0` or `1` (default `0`). `winsorize` requires finite `lower`/`upper`
probabilities with `0 <= lower <= upper <= 1`. `top` and `bottom` require a
positive `count`, default `include_ties` to true, and return nullable boolean
masks; disabling tie inclusion uses canonical row identity at the boundary.
`mean_fill` fills null float32/float64 values from the complete valid sample
while preserving NaN and the input floating type. Construction rejects every
invalid option before lowering. As with rolling, a whole-feature occurrence
keeps its feature name as the
output column while an occurrence nested inside a larger expression
materializes as a deterministically named `<output>__cf_cs_<index>` column,
and a filter below every cross-section feature becomes the shared
`<output>__cf_prefilter` node. Rank, percentile, demean, and z-score are
nullable float64; winsorize and mean-fill preserve float32/float64; top/bottom
are nullable boolean. `cs.mean` broadcasts the valid-sample mean to every
group row. The quantile selection masks include rows whose average rank,
divided by the valid group size, does not exceed the declared fraction.
`cs.residual(dependent, independent, group=...)` uses a two-pass,
pairwise-valid ordinary least-squares fit with an intercept; centering avoids
large-offset variance cancellation, and extreme values use a scaled fit when
centered statistics overflow or underflow. It returns null for missing
operands or a constant independent sample. The engine evaluates the frozen
complete-group semantics described in the [Rust runtime reference](rust-api.md).
The lowered node's frozen spec carries `configuration_version` and
`state_layout_version` 1, the
declared ordering and partition keys, the shared grouping, one entry per
output, the `allowed_lateness_micros` and `late_policy` values validated by
`compile_stream`, and the `nan_exclude_preserve_v1` value policy.

Analysis rejections surface as `CompileError` with the first issue's
`{path}: {code}: {message}`. Declarations outside the implemented lowerers —
including declaration-only `window_tumbling@1`/`window_hopping@1` nodes and
`linalg`/`parameter` uses that do not form the exact symbolic matrix compilation
shape above — fail with `unknown_primitive_version` rooted at the output or
`static_inputs.<name>`, in both batch and stream modes. Native stateful
operators retain their declared finality; explicit stream SQL uses the snapshot,
changelog, or batch-local semantics described in
[SQL composition](#sql-composition). Standalone array outputs fail
with `unknown_primitive_version` in batch mode; stream mode rejects them
earlier, at the analysis phase, with `unbounded_state` rooted at
`outputs.<name>` — the stream-safety rule for an array output with row-axis
lineage described above. Casts to non-portable targets fail with
`unsupported_type` at `outputs.<name>.cast.data_type`.

Stream plans also reject read-only queries that call volatile built-in
functions (for example `random()`) or the wall-clock built-ins `now`,
`current_date`, and `current_time` (aliases such as `current_timestamp`
and `today` included): `compile_stream` resolves every function in an
expression or SQL node's query against the built-in default function
registry, matching the resolved canonical name, and fails volatile and
wall-clock calls before any source opens, so the deterministic,
replay-safe lifecycle claims of those operators remain truthful.

Next: [Rust runtime reference](rust-api.md).
