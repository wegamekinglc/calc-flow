# File connector

[Documentation](../../README.md) / [Connectors](README.md) / File

Bind local Parquet, CSV, NDJSON, and Arrow IPC files to finite batch plans. The
streaming connector reads CSV, JSON Lines, and Parquet and publishes Parquet
through an atomic epoch sink.

Identity: `calc-flow-connectors/file/2.0.0`.

## Batch Parquet

A batch `Program` can bind a local Parquet file or a directory of Parquet
files by logical input name. Declare the exact input Arrow schema with
`table_input`. Use `cf.io.parquet_source(path)` for the input and
`cf.io.parquet_sink(path)` for an output. The finite plan supports a single
table source and one table output with a chain of row-local filters and
projections. It reads selected columns and can skip row groups using
supported integer comparisons. The input is read in file and row-group
order by one reader. `max_batch_bytes` also caps the scan's retained
metadata and the uncompressed size of each projected row group. If a
selected group exceeds that bound, increase the limit or rewrite the
input with smaller row groups. The sink writes in Rust and returns a
receipt with the output name, row count, size, and content digest.

Use `program.collect_async(sources)` to receive the named Arrow table, or
`program.write_async(sources, sinks, operation_id=..., options=options)`
to publish directly. The Parquet sink needs a local file snapshot for its
receipt. Compilation rejects incompatible sources such as MySQL and S3.
Export with `program.to_project(sources=sources, sinks=sinks, options=options)`
to preserve the DataFusion plan settings used for verification.
The target parent must exist, and publication creates the file only if it is
available for that operation. Persist the operation ID before starting a
write that must be checked after restart. The exported project's
`Runtime.compile_batch_project(...)` plan exposes
`await plan.verify_async(operation_id)` to read the already published
receipt. A retry with changed inputs or plan is a conflict. Batch project
targets use `best_effort` as their delivery setting and report publish
completion through the receipt. The writer checks the run deadline before
publication. An already-started blocking file read can finish after a
cancelled call returns. A process exit before publication can leave a
`.calc-flow-parquet-*` staging file next to the target. Remove that file
after confirming the owning process has stopped.

Before running [batch_parquet.py](../../../examples/batch_parquet.py),
[build and install the wheel from the current checkout](../../getting-started.md#build-and-install-from-source)
with the default file connector. The published `2026.12.5` wheel lacks
`cf.io`. The example collects rows without a sink, then binds a sink in
the exported project to publish the file and verify its receipt.

```bash
uv run --no-sync python examples/batch_parquet.py
```

## Batch CSV

A batch program can bind a local CSV file or a directory of CSV files using
`cf.io.csv_source(path)`. Declare an exact schema with `table_input`. The
reader checks that the header matches the declared names and order. Set
`header=False` for headerless input. Directories are scanned in sorted file
order, and empty files contribute zero rows.

The Rust scanner consumes complete CSV records, including quoted line breaks,
commas, and doubled quotes. It checks record shape and UTF-8 even when a query
projects fewer columns. Values are converted to Arrow only for columns used by
the query. Use `max_batch_rows` and `max_batch_bytes` to size batches. A
single raw record or an output batch beyond the byte budget returns an error.

```python
import calc_flow as cf

orders = cf.table_input("orders", schema=[cf.Field("id", "int64")])
program = cf.Program("orders", mode="batch", outputs={"ids": orders.select("id")})
sources = {"orders": cf.io.csv_source("orders.csv")}

ids = program.collect(sources)["ids"]
```

To publish instead of collecting a table, pass the same CSV source and a
`parquet_sink` to `Program.write_async`. The sink verifies that the input
snapshot still describes the files used in the query. Use a target outside
the source directory and retain the operation ID to verify publication later.

Project-v3 uses the same `calc-flow-connectors/file/2.0.0` identity with the
`csv/1` format reference on the source.

## Batch NDJSON

Bind a local newline-delimited JSON file or directory to a batch program
with `cf.io.ndjson_source(path)`. Use `table_input` to declare the exact
Arrow schema. A directory may contain `.ndjson` and `.jsonl` files, read in
sorted order. Blank lines and empty files contribute zero rows.

Use one UTF-8 JSON object per line. Field order is flexible. The reader
rejects unknown fields, duplicate field names, and absent or null required
fields. A missing nullable field produces null. The reader validates
primitive types, integer ranges, and temporal strings across the object
before converting the selected values with Arrow.

`max_batch_rows` limits the number of rows emitted at once. `max_batch_bytes`
limits each raw line, the total raw bytes in one batch, and the emitted Arrow
batch size. Newline bytes count toward the raw line limit. Projection still
validates the complete JSON object before converting the requested fields.

```python
import calc_flow as cf

orders = cf.table_input("orders", schema=[cf.Field("id", "int64")])
program = cf.Program("orders", mode="batch", outputs={"ids": orders.select("id")})
sources = {"orders": cf.io.ndjson_source("orders.ndjson")}

ids = program.collect(sources)["ids"]
```

Use `Program.write_async` with a `parquet_sink` to publish a target from the
same NDJSON snapshot. Put the target outside the source directory. The
Project-v3 source uses `calc-flow-connectors/file/2.0.0` with `json/1`.

## Batch Arrow IPC

Use `cf.io.ipc_source(path)` to bind a local Arrow IPC file or a directory
of `.arrow` files. A single file may also use the `.ipc` extension. Directory
entries must be regular files and are scanned in sorted filename order. The
source uses the `arrow_ipc/1` format reference with
`calc-flow-connectors/file/2.0.0`.

Declare the exact input schema with `table_input`. The file schema must match
the Project-v3 Arrow field names, order, types, and nullability without
additional schema or field metadata. This profile supports uncompressed V5
Arrow IPC file framing, native byte order, and the flat Project-v3 table
types. Write those files with `pyarrow.ipc.new_file` and
`pyarrow.ipc.IpcWriteOptions(compression=None)`. An Arrow IPC stream,
dictionary layout, or compressed body returns an execution error.

`max_batch_rows` defaults to 8,192 rows and `max_batch_bytes` defaults to
64 MiB. The scanner checks both against each complete physical record batch
before decoding, including unselected fields. Write smaller record batches
or raise the appropriate limit when a batch exceeds it. The file footer and
individual record metadata also have fixed caps of 8 MiB and 1 MiB,
respectively. The Rust scanner reads each uncompressed record body into one
bounded Arrow buffer and constructs arrays only for requested columns.
An empty physical record batch adds zero rows and scanning continues. A
schema-only file returns an empty table with the projected declared schema.

```python
import calc_flow as cf

orders = cf.table_input("orders", schema=[cf.Field("id", "int64")])
program = cf.Program("orders", mode="batch", outputs={"ids": orders.select("id")})
sources = {"orders": cf.io.ipc_source("orders.arrow")}

ids = program.collect(sources)["ids"]
```

Use the same input binding with `Program.write_async` and a `parquet_sink` for
direct publication with an operation receipt. Keep the output outside the
input directory so publication leaves the source snapshot unchanged.

## Group small streaming writes

For a streaming Parquet sink with managed checkpoints, set `target_part_rows` or
`target_part_bytes` in `sinks[].options` to group consecutive batches
with the same schema into one part. The byte target accounts for retained
Arrow buffers. A single batch above a configured target gets its own
part. The row target defaults to 65,536 when only a byte target is set,
and the byte target defaults to 64 MiB when only a row target is set.
The sink accepts up to 1,000,000 target rows and 256 MiB per target part.

Pending rows flush at each checkpoint boundary before the manifest is prepared.
Publication and recovery still use the same epoch directory and part inventory.
When the options are omitted, each accepted batch creates one part.

## Python example

Run [15_file_source.py](../../../examples/15_file_source.py) for both source
and sink directions. It composes `order_totals` with `pipe`, overloaded
multiplication/comparison, `with_columns`, `filter`, and `select`, then exports
a stream project with `Program.to_project()`.
`write_input` creates the two orders; `build_project(directory, format_name)`
selects the file codec; `run` waits for natural source completion, reads the
Parquet output, and checks both totals and the exactly-once delivery status.

The default Python wheel includes this connector. After
[preparing the Python environment](README.md#prepare-the-python-environment),
run the standalone [example 15](../../../examples/15_file_source.py):

```bash
uv run --no-sync python examples/15_file_source.py
```

The script creates and removes its own input, output, and checkpoint
directories. It repeats the same calculation for CSV, JSON Lines, and Parquet;
each format must produce totals equivalent to `[20.0, 60.0]` with
`exactly_once` delivery. No external service or environment variable is needed.

The graph and source codec share an explicit `id`, `quantity`, `price` schema;
quantity is cast from `int64` to `float64` before multiplication. Each run
uses new temporary state and deletes it on exit. Exactly-once status describes
that job's delivery; persistent restart recovery requires a stable checkpoint
root and sink identity, as described in [recovery ownership](README.md#recovery-ownership).

CSV and Parquet inputs must fit the configured file and batch bounds; JSON
Lines can advance in bounded row chunks.
The source skips zero-row CSV and Parquet files after checking compatibility
with any configured schema, then continues reading the snapshot.


## Parquet row-group replay

Set `"format": "parquet"` and `"parquet_row_group_replay": true` in a file
source's options to read a file in bounded Arrow batches and resume inside its
row groups. The source preserves file order and row order. It records the
absolute row, the row-group position, and a SHA-256 snapshot identity in each
cursor. On restart it validates the exact input membership, content, schema
declaration, and read limits before seeking past previously consumed rows.
Future batches keep the same boundaries and sequence numbers as a continuous
run. Empty Parquet files still have their schemas checked.

`max_batch_rows` controls output batch size independently of the Parquet
writer's row-group size. An Arrow batch that exceeds `max_batch_bytes` fails
before admission. `max_file_bytes` bounds each stored file and each row
group's uncompressed Parquet bytes. The local source hashes the full raw
snapshot at open with bounded scratch space. Reading resumes with direct
file access and skips decoding earlier row groups. On close, the source
cancels a running snapshot hash and settles discovery, footer reads, and
batch decoding before returning.

For managed jobs that must recover after the original files change or
disappear, construct a Rust source with
`FrozenFileSource::with_parquet_row_group_replay` and use explicit source
bindings. It reads
checksum-verified managed history and retains one compressed file buffer
charged to the history limit while decoding bounded batches.

Existing Parquet jobs keep the default file-boundary cursor behavior. Resume
an existing legacy checkpoint with `parquet_row_group_replay` omitted or
set to `false`. Start a new checkpoint lineage to enable row-group replay.

## Project configuration

These bindings also apply to graphs exported from Python expressions; follow
[expression-to-connector integration](README.md#connect-python-expressions-to-transports)
to supply physical graph bindings and explicit runtime/state settings.

```json
{
  "sources": [{
    "binding": "input",
    "connector": {
      "provider": "calc-flow-connectors",
      "name": "file",
      "version": "2.0.0"
    },
    "format": {"name": "csv", "version": "1"},
    "options": {
      "path": "data/orders.csv",
      "format": "csv",
      "header": true,
      "max_batch_rows": 8192,
      "max_batch_bytes": 8388608
    },
    "watermark": {"policy": "disabled"}
  }],
  "sinks": [{
    "binding": "output",
    "connector": {
      "provider": "calc-flow-connectors",
      "name": "file",
      "version": "2.0.0"
    },
    "format": {"name": "parquet", "version": "1"},
    "options": {"path": "output", "output": "orders"},
    "delivery": "exactly_once"
  }]
}
```

Paths reject traversal and symlink escapes. Epoch staging stays below the
configured output and becomes visible only through the transactional sink
protocol.

Use a separate output directory for each independent checkpoint lineage.
The sink holds an exclusive file lock under `.staging` while writing or
recovering. Use storage with reliable file locks and atomic directory renames.
A fresh epoch cannot replace an existing committed directory or discard
another lineage's prepared manifest. To retry a failed first publication,
keep the managed checkpoint location, plan and sink identifiers unchanged.
After publication the checkpoint supplies the identity. New manifests
record a lineage identifier and one SHA-256 digest covering the ordered
part names, lengths and individual content hashes. Recovery and commit replay verify the stored bytes. Older manifests
without these fields retain their inventory-only checks. Keep the original
checkpoint and output together when upgrading.

Recovery validates the requested epoch and output identity, requires the
on-disk manifest to equal the durable recovery evidence, and checks that every
listed Parquet part exists with no unexpected entries in the epoch directory.
It can finish a prepared epoch from staging when the final directory is absent.
A missing manifest or part, or inconsistent evidence, fails recovery before the
job resumes. An epoch with neither recovery evidence nor a managed staging or
final directory requires no recovery action.

Native rolling/cross-section [late diagnostic output](../rust-api.md#late-row-policy-contract)
can use a separate transactional file sink alongside normal output. Both sinks
participate in the same checkpoint epochs, including an epoch with no late rows.
Keep each sink's output identity and the checkpoint root stable for restart.
Exactly-once delivery is still proved separately for each graph output.
The [file recovery example](../streaming-guide.md#run-the-file-recovery-example)
checks these two directories independently across a cut and terminal restart.

See the [connector overview](README.md) for shared delivery, secret,
and recovery rules.
