# Table engine projects

[Table engine](README.md)

Use the [shared project guide](../projects-guide.md) for project-v3
serialization and storage. This guide describes the table graph, SQL
configuration, and source and sink bindings stored in a project.

- [Batch sources and Parquet publication](#batch-projects-and-connector-bindings)
- [Connectors, watermarks and delivery](#stream-projects-and-connector-bindings)
- [SQL aggregate output](#sql-aggregate-output)
- [Late output](#late-side-output-projects), [union and event windows](#union-and-event-time-windows),
  and [backward ASOF](#bounded-backward-asof-join)

## Batch projects and connector bindings

Set `runtime.mode = "batch"` and declare one [finite source](connectors/README.md)
with an exact Arrow schema in `sources[0].schema`. Omit `watermark`,
`data_sources`, and `static_inputs`. The plan takes one table input through
an unbranched chain of row-local projections and filters to one output.
Use non-volatile expressions or single-alias SQL without registered UDFs.

In Python, bind [local files or Kafka history](../python-api.md#projects-and-persistence)
by logical name with `program.to_project(sources=sources)`. Export maps
names to physical bindings. For local file inputs, add `sinks=sinks` to
publish Parquet. The sink uses `calc-flow-connectors/file/2.0.0`,
`parquet/1`, and `delivery = "best_effort"`. When exporting a project to
verify a previous write, pass the same batch `options` to `to_project` as
to `write_async` so the DataFusion plan settings match.
The file sink requires a local snapshot, so Kafka, S3, and database sources
support collection only.

`Runtime.compile_batch_project(project_json)` returns a `BatchConnectorPlan`
for these bindings. Use `Runtime.compile_batch_connector_project` to require
connector bindings explicitly. In Rust, use `compile_batch_connector_project`
with a connector registry snapshot. Compilation checks the bindings without
opening the endpoints. The sink binding determines which Python methods
you can use on the compiled plan.

- **Without a sink**, `plan.collect()` or `await plan.collect_async()` returns
  a dictionary mapping the physical output name to an Arrow table. Writing
  and verification require a sink.
- **With a compatible sink**, publish with `await plan.write_async(operation_id)`
  and check the receipt with `await plan.verify_async(operation_id)`. This
  plan rejects both collection methods.

The [batch Parquet example](../../examples/batch_parquet.py) uses the file
connector included in the [portable wheel](../getting-started.md#install-published-packages).
See the [publication rules](connectors/file.md#batch-parquet).

## Stream projects and connector bindings

A connector-backed stream project declares `runtime.mode`, graph nodes,
source/sink bindings, watermark policies, delivery requirements, and state
configuration. Compile it with `compile_stream_project(project)` and start
`StreamingRunner(plan)`. The plan supplies the registered connector factories
and managed state settings.

In an exact Arrow schema, `decimal128(precision, scale)` declares a fixed-point
field. Precision ranges from 1 to 38 and scale ranges from zero to the precision.
The connector must support that Arrow type for the selected format.

A source binding's `watermark` selects `{"policy": "source_provided"}`,
`{"policy": "disabled"}`, or `{"policy": "bounded_out_of_orderness"}` with
`column`, a nonnegative `delay_ms`, an optional `emit_interval_ms`, and an
optional positive `idle_timeout_ms`. A positive `emit_interval_ms` publishes
generated watermarks on that period. An omitted or zero `emit_interval_ms`
arms no watermark timer and publishes after every data batch that advances
the column's observed maximum.

For async results without durable restart, use `TableExpr.stream` or
`Program.stream` directly; their input iterables and runtime config are not
project configuration. See [streaming results](python-api.md#streaming-results).

For application-owned Python sources and durable sinks, use `program.compile_stream()`
and supply physical source/sink bindings plus a managed checkpoint runtime to the
runner, as in [example 10](../../examples/10_symbolic_streaming_recovery.py).
`PipelineBuilder.compile_stream()` remains the explicit graph alternative in
[example 04](../../examples/04_continuous_runtime.py).

For a stream Program, `program.to_project()` exports the graph with input
placeholders. To save a managed job configuration, pass
`program.to_project(sources=sources, sinks=sinks, checkpoint_directory=root)`.
Key the two mappings by logical name, set watermarks on the native sources,
and select delivery on the sinks. The document stores physical bindings and
the supplied state root. Omit `options` or set it to `None` for stream export.
With only connector table inputs, you can also launch directly using
[`Program.start_stream_async`](../python-api.md#native-stream-connectors).
The [connector guide](connectors/README.md) provides transport-specific fragments.
Secret references select a trusted resolver; credential values do not belong
in project options.

The generated [JSON Schema](../../schemas/project-v3.schema.json) is the field
reference. See [Python API](../python-api.md#projects-and-persistence) for method
usage and [architecture](../design.md#project-and-registry-design) for storage
and registry ownership.

## SQL aggregate output

Within a SQL node's `operator` object, optional `aggregate_output` accepts
`"snapshot"` or `"changelog"`. Omission defaults to `"snapshot"`; an explicit
snapshot has the same meaning and fingerprint and is omitted from canonical
serialization. `"changelog"` is valid only for a compact single-alias stream
aggregate and changes the node output schema and semantic identity. See
[changelog aggregate output](streaming-guide.md#changelog-aggregate-output)
for visible-group, operation, and recovery contracts.

Stream projects use separate operator kinds for complete relations.
`snapshot_sql` uses the latest relation from each alias.
`aligned_snapshot_sql` waits for a [shared application version](streaming-guide.md#version-aligned-snapshot-sql).
Both require `query` and `aliases`, allow `udfs`, and reject `aggregate_output`.
Switching between these kinds requires a new checkpoint lineage.

## Late side-output projects

Rolling and cross-section stream nodes select
`late_policy = {"kind": "side_output", "metrics_version": 1, "schema_version": 1}`
inside `operator.spec`. Both versions must be exactly 1.
Their derived ports are required Table `output` and `late`, each with an
exact schema. Omitted/empty output-port declarations are derived; explicit
declarations must match both names, required flags, and schemas. The late
schema is the operator input plus the
[nine diagnostic fields](streaming-guide.md#diagnostic-rows-and-control-messages).
Input names beginning with `_cf_late_` are rejected for this policy.

Export a stream-mode `LateOutputs` Program with `to_project()`.
For the [iterator example](streaming-guide.md#route-late-rows), logical
`normal`/`late` outputs become named expression exits with physical bindings
`normal.output`/`late.output`. The state's own ports remain `output`/`late`.
A raw single-state-node graph with both ports exposed instead uses bare
`output`/`late` bindings. Always inspect the plan or exported graph.

Every external output needs a Sink binding, including late output with no data.
Use independent directories and stable output identities for two
[file Sinks](connectors/file.md). Configure `delivery` on each binding and
check its effective guarantee; an ordinary late Sink does not inherit a
normal branch's exactly-once guarantee.

Connector-backed compilation owns these Source/Sink bindings and state
settings, so launch with `StreamingRunner(plan)`. Supplying the same bindings
again as runner arguments is rejected. Graph-only `Program.compile_stream`
requires application-owned bindings. Supply managed storage when checkpointing
is enabled.

Native validation applies to raw imported projects as well as Python exports.
Late-derived edges may reach only built-in single-input expression/SQL nodes
and Sinks. Temporal operators, Union, multi-input merges, external operators,
and array paths fail with `temporal_output_unavailable`. The restriction
follows the edge through allowed transforms; column names cannot override it.
Batch mode fails with `unsupported_mode`. Invalid policy versions, reserved
fields, and mismatched explicit schemas report `unsupported_version`,
`reserved_field`, and `schema_mismatch`.

Keep a new stable lineage for each policy/topology change and explicitly
record the source activation position and historical replay destination or
deduplication choice. Old Error/Drop project serialization and checkpoint
bytes retain their contract, but their checkpoints cannot initialize the new
policy. See [two-branch recovery](streaming-guide.md#durable-recovery-of-both-branches).
Project documents use format 3. Managed recovery uses v4 checkpoint manifests.
Both formats have versions independent of the package release.

## Union and event-time windows

Project v3 represents the built-in same-schema union with `kind: "union"`.
Both ports in this fragment are required and declare the same exact schema,
so the node also supports finite execution.

```json
{
  "id": "merge",
  "operator": {"kind": "union"},
  "input_ports": [
    {
      "name": "left", "kind": "table", "required": true,
      "schema": [{"name": "amount", "data_type": "float64", "nullable": false}]
    },
    {
      "name": "right", "kind": "table", "required": true,
      "schema": [{"name": "amount", "data_type": "float64", "nullable": false}]
    }
  ]
}
```

Window nodes require one exact table input schema. Geometry is expressed in
exact microseconds; `slide_micros` distinguishes a hopping window from a
tumbling window.

```json
{
  "id": "minute_totals",
  "operator": {
    "kind": "window",
    "spec": {
      "event_time_column": "event_time",
      "group_by": ["account"],
      "geometry": {"kind": "tumbling", "size_micros": 60000000},
      "aggregates": [
        {"function": "sum", "column": "amount", "output": "total"}
      ]
    }
  },
  "input_ports": [{
    "name": "input",
    "kind": "table",
    "required": true,
    "schema": [
      {"name": "event_time", "data_type": "timestamp[us]", "nullable": false},
      {"name": "account", "data_type": "string", "nullable": false},
      {"name": "amount", "data_type": "float64", "nullable": false}
    ]
  }]
}
```

Bounded Join nodes are another two-input table operator. Both inputs carry an
exact schema and declare bounds and limits. Inner join output names use the
declared prefixes. `"join_type": "left_semi"` and `"join_type": "left_anti"`
return the original left schema. The following fragment declares an inner join.

```json
{
  "id": "match",
  "input_ports": [
    {
      "name": "left",
      "kind": "table",
      "required": true,
      "schema": [
        {"name": "account_id", "data_type": "int64", "nullable": false},
        {"name": "authorized_at", "data_type": "timestamp[us]",
         "nullable": false}
      ]
    },
    {
      "name": "right",
      "kind": "table",
      "required": true,
      "schema": [
        {"name": "account_id", "data_type": "int64", "nullable": false},
        {"name": "paid_at", "data_type": "timestamp[us]", "nullable": false}
      ]
    }
  ],
  "output_ports": [],
  "operator": {
    "kind": "stream_join",
    "spec": {
      "join_type": "inner",
      "left_keys": ["account_id"],
      "right_keys": ["account_id"],
      "left_event_time": "authorized_at",
      "right_event_time": "paid_at",
      "bounds": {"before_micros": 300000000, "after_micros": 30000000},
      "limits": {
        "max_state_rows_per_side": 100000,
        "max_state_bytes_per_side": 134217728,
        "max_matches_per_input_batch": 1000000
      },
      "left_prefix": "authorization",
      "right_prefix": "payment"
    }
  }
}
```

## Bounded backward ASOF Join

ASOF has the independent operator kind `stream_asof_join`. Its nested `spec`
contains required `left` and `right` declarations, `tolerance_micros`, and
`limits`; `late_policy` defaults to `"error"`. Each side records ordered `keys`,
`event_time`, ordered `sequence_by`, and `prefix`. Limits are the whole-operator
`max_state_rows` and `max_state_bytes`; all numeric settings use the JSON-safe
integer domain. Unknown fields are rejected at every object level.

The two required table ports are `left` and `right`, each with an exact schema.
Key/time/sequence fields are non-null, and event time is `timestamp[us, UTC]`.
The derived `output` preserves left fields and makes all prefixed right fields
nullable. The [generated schema](../../schemas/project-v3.schema.json) defines the
complete serialized shape. Use the [immutable Python spec and builder](python-api.md#bounded-backward-asof-join)
or export an expression Program in stream mode to construct this graph.

The [ASOF guide](asof-join-guide.md) defines selection, watermark/idle waiting,
late policies, resource bounds, and recovery. A connector-backed project must
provide watermark progress on all source paths reaching ASOF. `stream_join`
has its own spec and checkpoint identity.
