# Verification

[Documentation](README.md) / 5.1 Verification

Run commands from the repository root unless a working directory is shown.
[AGENTS.md](../AGENTS.md#commands) maintains the complete CI/full-verification
command groups and toolchain rules. Its [verification policy](../AGENTS.md#verification)
defines the smallest local checks, three exceptions for local full testing, and
one non-blocking CI snapshot. Full regression gates run in regular CI; routine
benchmarks run twice daily on a separate schedule. The Python package release
verifies the portable distribution and runs its installed-wheel unit tests.
When v3 is selected, the workflow also verifies its artifacts and checks a
clean installation. Pending required CI results
permit handoff but do not permit merge. Keep build, coverage, release, and cache
outputs under `target/` in a constrained checkout.

## Documentation and examples

For an explicitly requested example run, prepare the environment using
[getting started](getting-started.md). Documentation-only edits use proportional
structure, link/anchor, diff, and necessary example checks; do not build native
code merely to review prose. The full example-run references below are not a
default documentation gate. For an
existing installation, `--no-sync` keeps its installed native package when
running examples:

```bash
uv run --no-sync python scripts/run_examples.py
python -m unittest scripts.test_run_examples scripts.test_release_config
uv run --no-sync ruff check examples
uv run --no-sync ruff format --check examples
git diff --check
```

The runner discovers numbered Python programs in order and runs the maintained
Rust user-example list. Use `--surface python` or `--surface rust` to select
one language. It skips the service-backed connector
read/write examples by default and stops with the first failing program's exit
code. Add `--include-services`
only after the [connector setup](table-engine/connectors/README.md) has prepared native
features, services, source data, and empty sink destinations.
Schema exporters are separate tools because generation updates a tracked
artifact. See [the example inventory](../examples/README.md).
Run the [quickstart notebook](../examples/notebooks/datafusion_quickstart.ipynb)
in a fresh Jupyter kernel with the target Python wheel installed. Both
calculation cells check the expected totals. Keep generated cell outputs
out of the checked-in notebook.

Check every relative Markdown link and heading anchor in changed documents,
including links from the repository and example indexes. Confirm that each
function guide links to a real program or clearly identifies a configuration
fragment. Expected values need runtime checks that remain active under Python
optimization; elapsed
time and platform-specific debug formatting are not fixed output contracts.

## Implementation surfaces

The repository command groups cover:

- Rust formatting, Clippy for libraries, binaries, tests and examples with all
  features, the core/PyO3 test harness, rustdoc, and workspace coverage.
- Python native installation, binding/adapter tests, and Ruff.
- Supply-chain policy and packaging/release helper tests.

The Rust test harness must inherit the same managed Python environment used
for PyO3 compilation, including NumPy, PyArrow, and interpreter library paths.
Connector coverage requires running Kafka, PostgreSQL, MySQL, and ClickHouse plus
the environment variables listed in [AGENTS.md](../AGENTS.md#commands).
Missing services block an attempted full coverage run; skipping that run locally
does not prove coverage or block a scoped handoff that records CI as unverified.

Linux coverage caches third-party Rust dependencies separately from regular
builds. The cache key includes the toolchain, lockfile, manifests, vendored
sources and coverage configuration. Each run still cleans the workspace and
collects a fresh combined profile with two concurrent Cargo build jobs.

Windows runs the Rust harness in parallel jobs with `--group core` and
`--group bindings`. The latter covers connectors and the bounded serial PyO3
test. The default local command still runs both groups. Windows keeps the
checkpoint regressions and soak tests serial. The full Windows pytest suite
uses an editable extension built with the workspace release profile, including
Thin LTO and one codegen unit. The job retains Cargo timings.

Linux CI validates the Coveralls comparison before uploading its Rust and
Python reports. If a base build contains only some of those flags, the
[baseline resolver](../scripts/resolve_coverage_baseline.py) requires a complete,
successful Linux run from that base's merged PR, with the same full source tree
at the actual measurement commit. Its latest attempt must contain both
successful coverage jobs and required test steps. Each coverage artifact must
match the run, head, and repository and have been created during its successful
job. This accepts successful jobs carried forward by a rerun, whose original
execution timestamps remain in GitHub's latest-attempt job records. Both
uploads use that verified comparison SHA; earlier failed attempts remain in the
run history. CI retains the run, attempt, jobs, and artifact provenance. A merge
commit whose PR head has a different full tree uses the default comparison
instead of relabeling that PR's measurement or blocking CI. Other unverifiable
partial bases block CI. Complete bases and absent reports keep the default
comparison, and coverage thresholds remain unchanged.

After checks, confirm generated contracts and whitespace:

```bash
git diff --exit-code -- schemas/project-v3.schema.json
git diff --check
```

## Dependency audit scope

The explicit `cargo audit` waiver for `RUSTSEC-2026-0235` is lockfile-only:
the optional `rkyv` dependency recorded through `rust_decimal` is not enabled
in the workspace build. Confirm the scope with
`cargo tree --workspace --all-features -i rkyv`; an enabled dependency path
requires a new security assessment. This waiver does not authorize compiled
or shipped vulnerable code. The maintained audit command is in
[AGENTS.md](../AGENTS.md#commands); the separate scoped dependency-policy
exceptions are recorded in [deny.toml](../deny.toml).

## Streaming stress and soak checks

The streaming tests exercise bounded zero-cost traffic, admission, cancellation,
graceful drain, resource closure, and task/reaper convergence. The checkpoint
fault/restart matrix uses the public runner facade and observes actual fault,
cancellation, and checkpoint probes.

The opt-in Linux soak harnesses each measure 1,200 seconds at a ten-second
cadence, collecting 120 RSS samples. Run them explicitly:

```bash
CALC_FLOW_STREAM_SOAK=1 cargo test -p calc-flow --lib runtime::streaming::soak::twenty_minute_two_source_slow_sink -- --ignored --exact --nocapture
CALC_FLOW_M5_CHECKPOINT_SOAK=1 cargo test -p calc-flow --lib runtime::streaming::soak::twenty_minute_epoch_checkpoint_restart -- --ignored --exact --nocapture
```

The first harness includes a 300-second warm-up. The checkpoint restart
harness runs three sequential child processes sharing a filesystem state root
and verifies cursor, epoch, output, watermark, and cleanup continuity.
These are verification procedures, not claims that a particular revision has
passed them.

## Performance and releases

Use the [benchmark suite](benchmark-suite.md), [SQL measurements](table-engine/sql-datafusion-performance.md),
and [warm-stream measurements](table-engine/warm-stream-performance.md) for timing work.
Do not run benchmarks alongside builds or tests. Preserve raw failed and
inconclusive results as well as successful ones.

The [Python release workflow](python-release.md) builds and verifies the
portable wheels and source distribution. It tests installed portable Linux
wheels across Python 3.9–3.14. When v3 is selected, the workflow builds and
verifies the x86-64-v3 wheels, checks Linux wheel vector instructions, and
smoke-tests a clean installation of the v3 Linux CPython 3.13 wheel. A pushed
release tag publishes each selected distribution through its own gates.
Benchmarks, soaks, audits, crate packaging, and documentation checks run
outside this workflow.

Next: [benchmark suite](benchmark-suite.md).
