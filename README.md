# Calc Flow

[![Linux CI](https://github.com/wegamekinglc/calc-flow/actions/workflows/ci-linux.yml/badge.svg?branch=main)](https://github.com/wegamekinglc/calc-flow/actions/workflows/ci-linux.yml)
[![Windows CI](https://github.com/wegamekinglc/calc-flow/actions/workflows/ci-windows.yml/badge.svg?branch=main)](https://github.com/wegamekinglc/calc-flow/actions/workflows/ci-windows.yml)
[![Scheduled Benchmarks](https://github.com/wegamekinglc/calc-flow/actions/workflows/benchmark-suite.yml/badge.svg?branch=main)](https://github.com/wegamekinglc/calc-flow/actions/workflows/benchmark-suite.yml)
[![Codacy Grade](https://app.codacy.com/project/badge/Grade/7416ea8873544e599089cf63aba3717d)](https://app.codacy.com/gh/wegamekinglc/calc-flow/dashboard)
[![Coverage Status](https://coveralls.io/repos/github/wegamekinglc/calc-flow/badge.svg?branch=main)](https://coveralls.io/github/wegamekinglc/calc-flow?branch=main)

Calc Flow is a Python calculation library for Arrow tables and stateful streams.
Compose typed expressions, SQL, and reusable Python functions in one pipeline.
Collect a dataset or iterate its results as data arrives. Rust provides the internal runtime:
DataFusion table execution, graph compilation, state, checkpoints, and recovery.
Calc Flow Studio, the local FastAPI and React application, lives in the
separate [calc-flow-studio](https://github.com/wegamekinglc/calc-flow-studio)
repository.

## Install

The Python quickstart below works with the portable
[calc-flow-python 2026.12.5](https://pypi.org/project/calc-flow-python/2026.12.5/)
package on CPython 3.9 or newer.

```bash
uv add calc-flow-python
```

The optional `calc-flow-python-v3` distribution targets Linux, macOS, and
Windows x86-64 processors with x86-64-v3 support. When it is published for the
version you need, install it with:

```bash
uv add calc-flow-python-v3
```

Both distributions provide the `calc_flow` import package. Install exactly one
in a clean environment. Importing with both present raises an `ImportError`. See
[getting started](docs/getting-started.md#install-published-packages) for CPU,
platform, and switching details.

Optional array providers:

```bash
uv add "calc-flow-python[numpy]"
uv add "calc-flow-python[jax]"
```

For the v3 distribution, use the corresponding extras on
`calc-flow-python-v3`. Both distributions install `pyarrow` and
`typing-extensions`. CPython 3.9–3.11 also requires `pyarrow-hotfix`.
NumPy and JAX are optional. The `array` extra installs both. The native Rust
runtime validates project documents without requiring Pydantic.

## Python quickstart

```python
import pyarrow as pa
import calc_flow as cf

data = pa.table({"a": [1, 3], "b": [2, 4]})
result = cf.compute(data, lambda t: t.select(total=t["a"] + t["b"]))
assert result.to_pydict() == {"total": [3, 7]}
```

`cf.compute` infers the supported Arrow schema and returns a `pyarrow.Table`.
The builder receives a `TableExpr`; indexing selects columns, operators compose
calculations, and `select`, `with_columns`, and `filter` return new declarations.
Use `await cf.compute_async(...)` in an event loop.

Add a read-only SQL stage with `t.sql(query)`, using the local alias `input`.
Use `cf.sql(query, orders=orders, fees=fees)` for explicit named table declarations.
SQL returns another `TableExpr`, so `pipe`, column operators, and table methods
compose before and after it. `expression.pipe(function, *args, **kwargs)` calls
an ordinary synchronous function once while building the calculation.

For synchronous one-input pipelines, `TableExpr.session` and `Program.session`
keep state between calls to `push`, `advance`, and `finish` on the caller's
thread. Sessions start in memory by default and support explicit durable
captures. See [stream sessions](docs/table-engine/python-api.md#stream-sessions) and the
[runnable session example](examples/37_stream_session.py).

For streams, use `async with output.stream(batches()) as results`, then
`async for table in results`. One native job retains state across batches and
owns cleanup. Declared event-time inputs default to validated nondecreasing
timestamps and watermarks that produce finalized results before EOF. Use
`watermarks` for explicit disorder or source-provided progress; see
[watermark policies](docs/table-engine/streaming-guide.md#watermark-policies).
A `Program` yields named `StreamOutput` events for multiple
outputs. The convenience stream runs without checkpoints by default and has
best-effort iterable delivery; durable recovery uses explicit source/sink
bindings and a managed checkpoint root.

Continue with [SQL and reusable pipelines](docs/table-engine/batch-guide.md#compose-sql-and-python-pipelines)
and the [first streaming pipeline](docs/table-engine/streaming-guide.md#first-python-continuous-job).
The [DataFusion quickstart notebook](examples/notebooks/datafusion_quickstart.ipynb)
walks through Arrow input, a SQL stage, and named batch outputs in Jupyter.
The runnable examples cover [SQL composition](examples/32_sql_expression_pipeline.py),
[stateful streaming](examples/33_streaming_pipeline.py), and
[named streaming outputs](examples/34_streaming_outputs.py).

For the [batch Parquet example](examples/batch_parquet.py),
[build and install from the current checkout](docs/getting-started.md#build-and-install-from-source).
The published `2026.12.5` wheel lacks the `cf.io` helpers used to collect
rows and publish a file. The source build enables the file connector by
default. See the [connector guides](docs/table-engine/connectors/README.md)
for other native build features, service setup, and runnable examples.

[Expression workflows](docs/symbolic-workflows.md) cover financial features,
recovery, static matrices, and joins. Use explicit `Runtime`, plans, `Batch`,
UDFs, and `PipelineBuilder` for runtime integrations and diagnostics.

The [Rust runtime reference](docs/rust-api.md) and
[native examples](crates/calc-flow/examples/README.md) cover implementation and
extension work. The `calc-flow` crate's exports remain available to those users.

For native applications, see the [Rust installation and quickstart](crates/calc-flow/README.md).
The quickstart works with [calc-flow 2026.12.5 on crates.io](https://crates.io/crates/calc-flow/2026.12.5).
Use the current source checkout for `BatchConnectorPlan`.
The [Rust release guide](docs/rust-release.md) covers packaging, external
consumers, and the registry dependency audit.

## Architecture

```text
crates/calc-flow  (Rust core: Batch, graph compiler, DataFusion, runners, stores)
  ├─ crates/calc-flow-connectors  (trusted transport implementations)
  └─ crates/calc-flow-python  (PyO3 _native binding + registered connectors)
       └─ python/calc_flow  (Python expressions, Arrow execution + integrations)
```

The native dependency edges are `crates/calc-flow ← calc-flow-connectors` and
`crates/calc-flow ← crates/calc-flow-python ← python/calc_flow`.
The PyO3 binding also links `calc-flow-connectors` for the enabled transports.

| Path                             | Purpose                                                                                                                                    |
|----------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|
| `crates/calc-flow/`              | Native core: batches, ports/operators, graph compiler, DataFusion runtime, UDF/provider registries, runners, checkpoints, project stores   |
| `crates/calc-flow-connectors/`   | Feature-gated batch and stream connectors for files, S3, Kafka, JetStream, databases, HTTP, and WebSocket                                  |
| `crates/calc-flow-python/`       | PyO3 binding exposing the core as `calc_flow._native`                                                                                      |
| `python/calc_flow/`              | Python expressions and SQL, `pipe`, Arrow collection, owned stream results, lowering, and runtime integrations                             |
| `schemas/`                       | `project-v3.schema.json`, the canonical generated project contract                                                                         |
| `examples/`                      | Executable Python expression and integration examples                                                                                      |
| `benchmarks/`                    | Benchmark workloads; scheduled regression gates and informational comparisons                                                              |

## Data and execution model

- Table data is Arrow-backed. The Rust runtime executes row expressions and SQL
  with DataFusion and owns native rolling, window, and cross-section operators.
- The [array engine](docs/array-engine/README.md) supports native kernels and
  explicitly registered NumPy and JAX providers. The providers evaluate a
  bounded, allowlisted expression language.
- Raw tables or arrays never cross a graph or runner boundary; they are wrapped
  in immutable `Batch` envelopes.
- Project documents are strict, data-only JSON/YAML with
  `format_version: 3`. They select batch or stream runtime mode explicitly.
  Both modes can reference registered connectors and named secrets without
  embedding credentials, callables, import paths, or table backend selectors.
- Ordinary DataFusion queries share a lazily initialized session per batch run.
  Queries that preserve input order use dedicated serial sessions. Exact column
  projections can reuse Arrow arrays directly. External-only NumPy/JAX runs
  return an empty DataFusion metrics list.
- Convenience batch calls return Arrow tables. Explicit plan execution returns
  named `Batch` outputs, per-node timings, metadata, and DataFusion diagnostics.
- Python executions accept reusable frozen `ExecutionOptions` with
  deep-copied strict-JSON settings and a cooperative, timezone-aware deadline
  normalized to UTC.
- `TableExpr.stream` and `Program.stream` own a single native job with bounded
  backpressure. Append SQL accepts one alias or the exact-schema
  [UNION ALL subset](docs/table-engine/relational-frontends.md#same-schema-union) in a stream. Ordinary aggregates and
  `GROUP BY` emit full cumulative snapshots; other SQL runs per batch.
  Stream-only `cf.snapshot_sql` queries complete latest relations across aliases;
  see [semantics and recovery](docs/table-engine/streaming-guide.md#complete-replacement-snapshot-sql).
- `Program(name, mode="batch")` or `Program(name, mode="stream")` fixes
  the lifecycle when the immutable program is created. Legacy
  `engine="sql"|"streaming"` is an exclusive alias; exactly one selector is
  required. `Program.execute` returns finite named tables or owned streaming
  results, respectively. `for_mode` creates an independent declaration wrapper
  for another lifecycle. Calls for the other mode fail.
- The source-driven `StreamingRunner` consumes a `StreamExecutionPlan`, owns
  async source/sink bindings, and returns a one-owner `StreamingJob`.
- Managed runner and durable session checkpoints use `LocalStateBackend`
  segments and strict v4 manifests. The runner proves exactly-once compatibility
  per requested output. Ordinary sinks can provide at-least-once delivery on a
  lossless replayable route. Async iterable convenience inputs provide best effort.

The capabilities and execution model are introduced in
[docs/introduction.md](docs/introduction.md). The complete component and
lifecycle design is in [docs/design.md](docs/design.md), and the practical
continuous tutorial is [docs/table-engine/streaming-guide.md](docs/table-engine/streaming-guide.md).

## Trusted extensions

Python applications may register trusted vectorized DataFusion scalar UDFs on
a `Runtime`. Every registration declares provider, name, version, exact Arrow
input types, return type, and volatility. Graph nodes select registrations
explicitly with `(provider, name, version)` references. Serialized projects
contain references only.

Runtime extension authors use `UdfRegistry` for native DataFusion UDFs and
`ProviderRegistry` for explicitly registered external operators.

## Project contracts

Calc Flow accepts strict project-v3 documents. Read
[projects and persistence](docs/projects-guide.md) for validation,
serialization, and reloading a graph. Historical changes are recorded in
[CHANGELOG.md](CHANGELOG.md).

## Development

Large Cargo and Maturin outputs should use the repository `target/` tree.
The complete CI/full-verification command reference is below. Local changes use
the smallest affected checks under [AGENTS.md Verification](AGENTS.md#verification);
full regression and Rust 90% coverage belong to
CI; routine benchmark measurements run on their own schedule:

```bash
uv sync --extra dev
cargo fmt --all --check
cargo clippy --workspace --lib --bins --tests --examples --all-features -- -D warnings
uv run python scripts/run_rust_tests.py
CALC_FLOW_CONNECTOR_CONTAINERS=1 \
  CALC_FLOW_KAFKA_BOOTSTRAP=localhost:9092 \
  CALC_FLOW_PG_TEST_URL=postgresql://postgres:postgres@localhost:5432/postgres \
  CALC_FLOW_MYSQL_TEST_URL="${CALC_FLOW_MYSQL_TEST_URL:?set the MySQL test URL}" \
  CH_TEST_URL=http://localhost:8123 \
  uv run python scripts/run_rust_coverage.py
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps

uv run maturin develop
JAX_PLATFORMS=cpu uv run pytest python/tests -q
JAX_PLATFORMS=cpu uv run --no-sync python scripts/run_examples.py
uv run ruff check .
uv run ruff format --check .
```

Regular CI runs `cargo audit`, `cargo deny --locked check`, core package
inspectors, and isolated wheel smoke tests. The Python release workflow builds,
verifies, and publishes core package artifacts. See [AGENTS.md](AGENTS.md) for
the maintained repository commands and constraints.

## Documentation

- **[Documentation index](docs/README.md)** — reading order for all published docs
- **[Introduction](docs/introduction.md)** — capabilities, vocabulary, and execution modes
- **[getting started](docs/getting-started.md)** — installation and smoke test
- **[Executable examples](docs/examples.md)** — verified example matrix and runner
- **[Table engine](docs/table-engine/README.md)** — Arrow tables and native operators
- **[SQL engine](docs/table-engine/sql-engine.md)** — DataFusion planning and SQL execution modes
- **[Streaming engine](docs/table-engine/streaming-engine.md)** — sessions, jobs, event time, checkpoints, and delivery
- **[Batch calculations](docs/table-engine/batch-guide.md)** — expressions, SQL, UDFs, and async execution
- **[Arrays and matrices](docs/array-engine/guide.md)** — NumPy/JAX and static weights
- **[Continuous streaming](docs/table-engine/streaming-guide.md)** — source-to-recovery tutorial
- **[Connectors](docs/table-engine/connectors/README.md)** — transport configuration and guarantees
- **[Projects and persistence](docs/projects-guide.md)** — JSON/YAML and file stores
- **[Python API](docs/python-api.md)** — Python surface and examples
- **[Expression workflows](docs/symbolic-workflows.md)** — batch, stream,
  recovery, static matrix, and performance workflows
- **[Rust runtime reference](docs/rust-api.md)** — native surface and examples
- **[API reference](docs/api-reference.md)** — supported surfaces at a glance
- **[Expression API](docs/symbolic-api.md)** — declarations, analysis, and compile requirements
- **[Design and architecture](docs/design.md)** — component ownership and execution design
- **[Verification](docs/verification.md)** — documentation, examples, and implementation checks
- **[Python release guide](docs/python-release.md)** — packaging, verification,
  Trusted Publishers, and the PyPI procedure
- **[Rust release guide](docs/rust-release.md)** — crate packaging, external
  consumers, dependency audit, and the crates.io procedure
- **[Benchmark suite](docs/benchmark-suite.md)** — current workloads, timing
  scopes, external-engine comparisons, and regression gates
- **[Changelog](CHANGELOG.md)** — the single history of changes

## License

Apache-2.0 — see [LICENSE](LICENSE).
