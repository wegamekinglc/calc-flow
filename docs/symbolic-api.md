# Expression API

[Documentation](README.md) / 3.3 Expression API

On this page:

- [Declarations and analysis](#symbolic-declarations-and-static-analysis)
- [SQL composition](table-engine/expressions.md#sql-composition)
- [Compilation](#symbolic-compilation)
- [Event-time window aggregation](table-engine/expressions.md#symbolic-event-time-window-aggregation)
- [Bounded stream joins](table-engine/expressions.md#symbolic-bounded-stream-joins)
- [Bounded backward ASOF Join](table-engine/expressions.md#symbolic-bounded-backward-asof-join)
- [RSI and ATR calculations](table-engine/expressions.md#rsi-and-atr-calculations)
- [MACD components](table-engine/expressions.md#macd-components)
- [Native array compilation](array-engine/expressions.md#native-array-compilation)
- [Matrix compilation](array-engine/expressions.md#symbolic-matrix-compilation)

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

Start with [batch calculations](table-engine/batch-guide.md); the
[Python reference](table-engine/python-api.md#compute-arrow-data) defines convenience execution,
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

See [declaring table expressions](table-engine/expressions.md#declare-table-expressions) for a table input,
column operations and named outputs.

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

`Program.analyze(runtime=None, /, *, mode=None, options=None)` and
`Program.explain(runtime=None, /, *, mode=None, options=None)` select a default `Runtime`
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
  [native array session](array-engine/python-api.md#native-array-sessions) on a supported sequence.
  Existing NumPy/JAX stream-mode array outputs carrying row-axis lineage are
  reported as unbounded state.

`analyze` returns an immutable `AnalysisResult` carrying `mode`,
`program_fingerprint`, `capability_session_id`, `capability_revision`, an
`issues` tuple, and an optional `query` report. The report describes node and
edge paths, schemas, history and lifecycle support. Pass `AnalysisOptions`
to `analyze` or `explain` to request a
[portability comparison](table-engine/query-history-portability.md).
Each finding is an immutable `AnalysisIssue` with a stable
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
Use a [portability request](table-engine/query-history-portability.md) to require a proved
batch and stream comparison before compilation.
Compilation is declaration processing only. On a preparation-cache miss, it
captures one immutable capability snapshot and lowers one strict project-v3
document. Native compilation performs final port, kind, schema,
topology, and fingerprint validation. No data object, source, sink, or runner
is accepted, and no symbolic Python runs while a compiled plan executes.

The [table expression reference](table-engine/expressions.md#row-local-compilation)
describes supported scalar operations, type conversions and row-local
lowering.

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

Each `Runtime` owns a bounded symbolic compile cache. Calls without a runtime
share the process default `Runtime` and its cache. An explicit runtime keeps
its own registrations and cache. For table calculations, the entry point
determines what can be reused.

- Table `compute` and `collect` can reuse the lowered project document and
  binding names. For eligible graphs the runtime also
  [forks a cached plan](symbolic-design.md#compile-cache-and-inspection).
  Each call runs independently and leaves explicitly compiled plans untouched.
- `Program.compile_batch` returns the cached plan for a matching key.
- `Program.compile_stream` caches immutable project JSON after successful
  native compilation. Each call returns a fresh plan because a
  `StreamingRunner` consumes its plan. Compile again and create fresh bindings
  and a runner for each job or restart.
- Each convenience `stream` owns a fresh plan and one native job. State
  persists inside that job until termination.

`Program.to_project` exports the same lowered data-only graph for persistence.

The explicit compilation key includes the program fingerprint, batch/stream
mode, stream lateness policy, DataFusion configuration and exact input
declaration bytes (including schemas). Python object identity plays no part
in the key. Compilation holds the runtime's registration lock. A cache hit
can skip repeated analysis and capability reconstruction. The runtime still
checks any [portability request](table-engine/query-history-portability.md)
before using a cached entry.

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
[managed recovery](table-engine/streaming-guide.md#checkpoints-and-recovery).
