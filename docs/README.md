# Calc Flow documentation

Read these pages in order for an introduction to Calc Flow, or choose the
feature you need. Function guides explain usage with runnable examples. Design
pages explain how the implementation provides those behaviors.

## 1. Overview and first run

1. [Introduction](introduction.md): capabilities, vocabulary, and execution modes.
2. [Getting started](getting-started.md): installation and a first
   calculation.
3. [Example learning paths](examples.md) and the
   [DataFusion quickstart notebook](../examples/notebooks/datafusion_quickstart.ipynb).

## 2. Function guides

- [Array engine](array-engine/README.md) covers native arrays, prepared graphs,
  sequence sessions, and explicit NumPy/JAX providers.
- [Table engine](table-engine/README.md) covers Arrow relations, expressions,
  SQL, and batch and streaming operators.
- [SQL engine](table-engine/sql-engine.md) explains DataFusion planning,
  query execution, SQL result modes, and their state requirements.
- [Streaming engine](table-engine/streaming-engine.md) explains jobs,
  sessions, progress, state, checkpoint recovery, and delivery.
- [Operator contracts](array-engine/operators.md) identifies shared
  calculations and the current boundaries of each entry point.

1. [Batch calculations](table-engine/batch-guide.md): `compute`, expressions, SQL, `pipe`,
   named collection, financial functions, and async execution; examples 01,
   02, 05, 09, and `32_sql_expression_pipeline.py`. Example 03 covers typed UDFs.
2. [Arrays and matrices](array-engine/guide.md) covers native arrays, ArrayExpr,
   NumPy and JAX providers, table-to-matrix composition, and static weights.
   Start with the [native Array example](../examples/native_arrays.py) or examples
   06, 07, and 11.
3. [Continuous streaming](table-engine/streaming-guide.md) starts with
   [example 37](../examples/37_stream_session.py) for synchronous batch pushes
   and watermark advancement. Use `33_streaming_pipeline.py` and
   `34_streaming_outputs.py` for async streams and named events. Continue to
   sources, sinks, event time, windows, bounded joins, and recovery in
   examples 04, 08, 10, 12, and 13.
   [Backward ASOF Join](table-engine/asof-join-guide.md) uses example 35 for final
   trade/quote matching, watermark waiting, state bounds, and recovery.
4. [Expression workflows](symbolic-workflows.md): financial features, analysis,
   composition, and batch/stream execution; examples 09–13.
5. [Projects and persistence](projects-guide.md): validate, serialize, save,
   load, and execute a project; example 14.
6. [Connectors](table-engine/connectors/README.md): overview and one guide per connector,
   with Python examples for every supported read/write direction, service setup,
   configuration, and delivery limits.

## 3. API references

- [DataFrame and SQL relations in Rust and Python](table-engine/relational-frontends.md).
- [Final DISTINCT over bounded history](table-engine/bounded-global-distinct.md).
- [Complete-history sorting and top-k](table-engine/bounded-global-ordering.md).
- [Analytic functions over bounded history](table-engine/bounded-analytic-over.md).
- [Query history and strict portability checks](table-engine/query-history-portability.md).

1. [API reference](api-reference.md): public surfaces, errors,
   and package/protocol versions.
2. [Shared Python API](python-api.md) covers installation, runtime, options,
   providers, and persistence. See the
   [table Python API](table-engine/python-api.md) and
   [array Python API](array-engine/python-api.md) for engine entry points.
3. [Expression API](symbolic-api.md): declarations, ordering requirements,
   analysis, and compilation.
4. [Rust runtime reference](rust-api.md): internal types, operator traits, and
   examples for runtime contributors and extension authors.

The [Rust release guide](rust-release.md) covers crates.io packaging, external
consumer checks, and publication gates.

The [project schema](../schemas/project-v3.schema.json) defines the serialized
project contract.

## 4. Design and implementation

1. [Shared architecture](design.md) describes component ownership, the data
   model, and extension boundaries.
2. [Table architecture](table-engine/architecture.md) describes execution,
   native state, recovery, and delivery.
3. [Stream runtime contract](table-engine/runtime-envelope.md) defines messages,
   ordering, backpressure, progress, and checkpoint publication.
4. [Symbolic compiler design](symbolic-design.md) covers shared analysis,
   static values, and compile caches. The
   [table expression compiler](table-engine/compiler.md) covers SQL planning and
   table stage lowering.

## 5. Development and operations

1. [Verification](verification.md): checks for examples, documentation, and
   each implementation surface.
2. [Benchmark suite](benchmark-suite.md) covers correctness, timing, and
   regression gates, including the scheduled
   [report operator comparisons](benchmark-suite.md#report-operator-comparisons).
3. [SQL performance controls](table-engine/sql-datafusion-performance.md): partitioning,
   telemetry, rewrite limits, and measurements.
4. [Warm-stream measurements](table-engine/warm-stream-performance.md): persistent jobs,
   sparse appends, latency interpretation, and reproduction.
   [Table engine benchmarks](table-engine/benchmarks.md) covers stream operator
   jobs, cross-sections, Join, and ASOF.
5. [Python release guide](python-release.md) and [Rust release guide](rust-release.md)
   cover packaging and publication.

## History and maintenance

[CHANGELOG.md](../CHANGELOG.md) is the single change history. Guides and design
pages describe the implementation in this checkout; dated plans, migration
narratives, and results for individual commits belong in history.

Maintain one executable inventory in [examples/README.md](../examples/README.md).
Each function guide links to its programs and explains inputs, operations,
expected results, and limits. Keep implementation details in design pages.
Update this reading order when adding a page.
