# Projects and persistence

[Documentation](README.md) / 2.5 Projects and persistence

A project stores a graph and execution configuration as data. Use it to save a
calculation or validate it on another entry point. Saving a project does not
save a running job's state; streaming state belongs to
[managed checkpoints](table-engine/streaming-guide.md#checkpoints-and-recovery).
See [table engine projects](table-engine/projects.md) for connector bindings,
SQL output modes and recoverable stream topologies.

## Save, load, and execute a graph

Run [14_project_persistence.py](../examples/14_project_persistence.py):

```bash
uv run --no-sync python examples/14_project_persistence.py
```

The example starts with the addition graph from the introduction and performs
these operations:

1. Build a Python expression `Program` and export it with `program.to_project()`.
2. Round-trip its data through canonical JSON and safe YAML.
3. Save and reload the document with `FileProjectStore.create_blocking()`
   and `get_blocking()`.
4. Compile the loaded document through `Runtime` and call `plan.execute()`
   with Arrow input.
5. Check that totals remain `[3, 7]` and the original program is unchanged.

It prints the totals and a round-trip confirmation. Its temporary store is
cleaned up on exit. For persistent application storage, provide a stable
directory to `FileProjectStore` instead.

## Export expressions and retain the right names

The first part of example 14 uses the public export method:

```python
import pyarrow as pa

import calc_flow as cf

data = pa.table({"a": [1, 3], "b": [2, 4]})
t = cf.table_input("numbers", schema=data.schema)
program = cf.Program(
    "saved-totals", mode="batch", outputs={"totals": t.select(total=t["a"] + t["b"])}
)
document = program.to_project()
```

`program.collect({"numbers": data})` returns the logical output `"totals"`.
After export and reload, this graph's native batch plan instead executes with
`"input"` and exposes `"output"`. Multi-branch graphs can have qualified physical
names. Use the document's bindings when reloading; Python logical aliases are
not serialized or reconstructed from project-v3.

[`Program.to_project`](table-engine/python-api.md#reusable-programs-and-collection)
defaults to the Program's mode. An explicit `mode` must match its lifecycle.
Pass a registered runtime for provider-dependent graphs. Without connector
bindings the document stores the native graph and input placeholders.

To save a [batch connector project](table-engine/projects.md#batch-projects-and-connector-bindings),
pass `sources` and optionally `sinks` by logical name. Batch `options` can
preserve DataFusion plan settings. For a [managed stream project](table-engine/projects.md#stream-projects-and-connector-bindings),
pass `sources`, `sinks`, and `checkpoint_directory` together. Export maps
each binding to its physical name. Both forms return a `ProjectDocument`
that the same store and serialization helpers accept.

## Document and store APIs

`ProjectDocument` validates the strict project-v3 model. Use
`calc_flow.store.export_project_json` / `import_project_json` and the matching
YAML functions for serialization. Use the `FileProjectStore` methods
`create_blocking`, `put_blocking`, `get_blocking`, `list_blocking`, and
`delete_blocking` outside an active event loop. In async code, await the
corresponding `create`, `put`, `get`, `list`, and `delete` methods.
Creation requires a new project identity. A put accepts an existing or new
identity.

Unknown fields, duplicate JSON keys, executable objects, and unsafe YAML
content fail validation. Project documents contain exact UDF/provider
references; register their trusted implementations in the receiving runtime
before compilation. Input data passed directly to a plan is supplied again
when executing a reloaded batch graph.

## Static input declarations

A stream project declares immutable side inputs in the root `static_inputs`
array. Each entry names an external input port with no incoming edge or
source binding. This project fragment declares a static table on `weights`.

```json
{
  "graph": {
    "name": "static-inputs",
    "nodes": [
      {
        "id": "merge",
        "operator": {"kind": "union"},
        "input_ports": [
          {"name": "left", "kind": "table", "required": true},
          {"name": "weights", "kind": "table", "required": true}
        ]
      }
    ]
  },
  "static_inputs": [
    {
      "kind": "table",
      "name": "weights",
      "mutability": "static",
      "schema": [
        {"name": "factor", "data_type": "float64", "nullable": false}
      ]
    }
  ]
}
```

An array-valued input declares the provider identity instead of a schema:

```json
{
  "kind": "array",
  "name": "weights",
  "mutability": "static",
  "backend": "numpy",
  "dtype": "float64",
  "shape": [3]
}
```

`mutability` accepts only `static`. Validation is strict and fail-closed:

| Rule                                   | Failure path                                        |
|----------------------------------------|-----------------------------------------------------|
| Unique portable SQL identifier names   | `static_inputs[i].name`                             |
| Name must be a graph external input    | `static_inputs[i].name` (`unknown_binding`)         |
| Name must not be a source binding      | `static_inputs[i].name` (`source_binding_conflict`) |
| Unique table field names               | `static_inputs[i].schema[j].name`                   |
| Table fields in the digest-v1 type set | `static_inputs[i].schema[j].data_type`              |
| Array backend of 1 to 64 bytes         | `static_inputs[i].backend`                          |
| Array dtype in the digest-v1 set       | `static_inputs[i].dtype`                            |
| Array rank at most 16                  | `static_inputs[i].shape`                            |

The declaration joins the compiled plan's semantic fingerprint, so changing it
selects a fresh lineage. Live values never enter the document: the caller
supplies them per job through the runner, and a restart with a different value
is rejected against the recorded digest before sources open. See
[static inputs](table-engine/streaming-guide.md#static-inputs) for the runner semantics and
the digest contract. An empty declaration array is omitted from canonical
JSON when no static values are declared.

Next: [connectors](table-engine/connectors/README.md).

## Moved sections

The following section links lead to the table engine documentation.

<a id="stream-projects-and-connector-bindings"></a>

[Stream projects and connector bindings](table-engine/projects.md#stream-projects-and-connector-bindings)

<a id="sql-aggregate-output"></a>

[SQL aggregate output](table-engine/projects.md#sql-aggregate-output)

<a id="union-and-event-time-windows"></a>

[Union and event-time windows](table-engine/projects.md#union-and-event-time-windows)

<a id="bounded-backward-asof-join"></a>

[Bounded backward ASOF Join](table-engine/projects.md#bounded-backward-asof-join)
