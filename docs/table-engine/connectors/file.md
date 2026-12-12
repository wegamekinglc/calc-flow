# File connector

[Documentation](../../README.md) / [Connectors](README.md) / File

Read finite files or directory snapshots as CSV, JSON Lines, or Parquet,
and write Parquet output through an atomic epoch sink.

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
`program.write_async(sources, sinks, operation_id=...)` to publish directly.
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

Run [batch_parquet.py](../../../examples/batch_parquet.py) with the default
wheel. The example checks collected rows, the exported project's
publication receipt, and the published file independently.

```bash
uv run --no-sync python examples/batch_parquet.py
```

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
