# HTTP connector

[Documentation](../../README.md) / [Connectors](README.md) / HTTP

Poll an HTTP endpoint for JSON Lines with response limits, retries, and
conditional-request validators. This connector is source-only.

Identity: `calc-flow-connectors/http/2.0.0`.

## Python example

Run [20_http_source.py](../../../examples/20_http_source.py).
`build_project` resolves `CALC_FLOW_HTTP_URL`, enables conditional requests,
and bounds requests and decoded batches. `run` waits for two delivered rows,
drains the polling job, and verifies Parquet totals `[20.0, 60.0]` with
best-effort delivery.

Build a Python wheel with `--features connector-http`, retaining the
default file connector for output. Follow the
[shared environment preparation](README.md#prepare-the-python-environment)
before the service commands below.

Serve the included [two JSON Lines orders](../../../examples/data/orders.jsonl):

```bash
uv run --no-sync python -m http.server 8000 --bind 127.0.0.1 --directory examples/data
```

In another terminal:

```bash
export CALC_FLOW_HTTP_URL=http://127.0.0.1:8000/orders.jsonl
uv run --no-sync python examples/20_http_source.py
```

The source bounds requests and response sizes, enables conditional requests,
and requests best-effort delivery. The static server's Last-Modified validator
prevents unchanged polls from duplicating the sample. A real endpoint must
return newline-delimited JSON objects, with stable ETag or Last-Modified
validators to suppress unchanged responses; a JSON array is a different
format. Validators do not make historical representations replayable.

The calculation uses `cf.table_input`, `pipe(order_totals)`, overloaded
arithmetic/comparison, and `with_columns` → `filter` → `select`, then exports
with `Program.to_project()`. The JSON decoder infers fields in
name order (`id`, `price`, `quantity`). The declared schema follows that order.
Quantity is `int64` and is explicitly cast to `float64` before multiplication.

The native connector has no sink direction; this example writes its result
through the file connector. Output files and temporary checkpoints are
removed on exit, and a new invocation starts a new lineage.

Stop the demo server with Ctrl-C after the consumer completes.

## Project configuration

These bindings also apply to graphs exported from Python expressions; follow
[expression-to-connector integration](README.md#connect-python-expressions-to-transports)
to supply physical graph bindings and explicit runtime/state settings.

HTTP requires the `url` secret slot and optionally accepts an `authorization`
secret. The Python example uses this source binding:

```json
{
  "binding": "input",
  "connector": {
    "provider": "calc-flow-connectors",
    "name": "http",
    "version": "2.0.0"
  },
  "format": {"name": "json", "version": "1"},
  "secrets": {
    "url": {"resolver": "environment", "key": "CALC_FLOW_HTTP_URL"}
  },
  "options": {
    "conditional": true,
    "poll_interval_ms": 1000,
    "timeout_seconds": 10,
    "max_retries": 2,
    "max_response_bytes": 8388608,
    "max_batch_rows": 8192
  },
  "watermark": {"policy": "disabled"}
}
```

Add a named secret reference in the `authorization` slot when the endpoint
needs an Authorization header. If a declared reference cannot be resolved, or
the resolver cannot establish whether it was declared, opening fails instead of
sending an anonymous request. Bounded polling options also include
`retry_backoff_ms`. TLS verification is enabled unless `insecure` is
explicitly true.

The source returns a data batch as soon as it decodes the response.
`poll_interval_ms` sets the earliest time for the next request, measured
from when the batch is ready. Cancelling a poll during that wait preserves
the deadline for the next poll. A `304 Not Modified` response waits one poll
interval before emitting `Idle`. If that wait is cancelled, the next call
finishes the pending wait and returns `Idle`.

The source updates ETag and Last-Modified validators only after successfully
decoding a response body. These validators can suppress unchanged responses.
HTTP polling is unreplayable, so its output route should request
`"delivery": "best_effort"`.

### Fixed-schema NDJSON

By default, HTTP infers the schema from each response, including when the
project binding declares a schema. To decode against that declaration, add
`"fixed_json_schema": true` to the source's `options` and declare its fields
in `sources[].schema`. The following fragment shows both members of the same
source binding. Keep the other binding members and options from above.

```json
{
  "options": {"fixed_json_schema": true},
  "schema": [
    {"name": "id", "data_type": "int64", "nullable": true},
    {"name": "price", "data_type": "float64", "nullable": true},
    {"name": "quantity", "data_type": "int64", "nullable": true}
  ]
}
```

The flag accepts only JSON booleans. Omit it or set it to `false` to use
inference. With the flag enabled, the source requires a nonempty schema with
unique field names and validates it before opening. It decodes each changed
response as NDJSON using the declared field order, Arrow types, and
nullability. Unexpected fields and records that fail schema validation cause
a decode error. `max_batch_rows` still limits decoded rows, and
`max_response_bytes` limits both the response body and decoded Arrow memory.
The Rust `http` Cargo feature includes the fixed decoder. Python wheels built
with `connector-http` expose the same project binding option.

See the [connector overview](README.md) for shared delivery, secret,
and recovery rules.
