# Expression computation workflows

[Documentation](README.md) / 2.4 Expression workflows

Calc Flow's Python expression API, imported from `calc_flow`, declares
immutable calculations. Table programs and provider graphs lower to project-v3.
[Prepared native arrays](array-engine/python-api.md#prepared-native-array-graphs)
compile a finite array graph from the same declarations. The lowered native
operations execute their compiled kernels.
Explicitly registered runtime providers and application-owned Python sources
and sinks can still invoke Python through their normal interfaces. This guide
connects the public declarations to batch, continuous, recovery,
array-provider, and performance workflows implemented in Calc Flow.

The complete declaration reference is in the [expression API](symbolic-api.md).
Use this guide to choose an executable example and understand the boundary
between compile-time facts and runtime measurements.
Use the environment prepared in [getting started](getting-started.md) for
the run commands.

Use the [table workflows](table-engine/workflows.md) for batch SQL, financial
features, continuous windows and joins. Use the [array workflows](array-engine/workflows.md)
for prepared native batch graphs or static NumPy and JAX matrices.

## Read capability failures

Call `Program.analyze` before compile when displaying several declaration
issues at once. Each `AnalysisIssue` has a stable path, code, and message;
common codes include `capability_mismatch`, `ordering_required`,
`schema_mismatch`, and `unbounded_state`. Compilation raises `CompileError` for
the first unsupported declaration or lowering rule.

The native project compiler performs a final provider gate. For example,
`11_symbolic_static_matrix.py` first compiles without NumPy registration and
shows the strict `missing_provider` `ConfigError`, then registers NumPy and
continues. Do not catch a generic exception and continue with a different
backend: provider identity is part of the compiled plan and its fingerprint.

## Interpret performance output

`Program.explain(runtime, mode=...)` reports deterministic compile-time facts:

- shared expression, rolling, cross-section, event-window, and array stages;
- bounded row or duration retention and watermark finality;
- selected provider identity and calls per micro-batch;
- table-to-dense, host-to-device, and result-attachment copy boundaries; and
- known static-weight bytes.

These are plan estimates and shape facts, not sampled runtime telemetry. Use
execution timings, stream status, provider metadata, and process metrics for
measured latency, resident memory, and copy volume. A plan estimate can explain
where work must occur; it cannot promise a device transfer time or peak RSS.

For implementation details, continue with [symbolic compiler design](symbolic-design.md).
For serialization, continue with [projects and persistence](projects-guide.md).
