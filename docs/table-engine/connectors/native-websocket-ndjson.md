# Fixed-schema WebSocket to NDJSON

[Documentation](../../README.md) / [Connectors](README.md)

Use the `calc-flow-connectors/websocket-fixed/1.0.0` source and
`calc-flow-connectors/ndjson-stdout/1.0.0` sink to run the transport and
calculation in Rust. Select both identities in a stream project and use
the existing `Runtime.compile_stream_project` and `StreamingRunner` APIs.
The feature is opt-in when building the wheel. The stdout sink is available
on Linux with a mounted procfs and a pipe on stdout.

## Run an example

Build and install a wheel with the `connector-websocket` Cargo feature.
Run the commands from the repository root.

```sh
uv run --no-sync maturin build --release --locked --features connector-websocket \
  --out target/native-connector-wheels
uv pip install --reinstall target/native-connector-wheels/*.whl
```

Start the [sample WebSocket service](websocket.md#python-example) in a
separate terminal. The following command runs the
[orders project](../../../examples/data/native_websocket_ndjson.json)
and passes each NDJSON line to the pipe consumer. Stop the example with
Ctrl-C.

```sh
export CALC_FLOW_WS_URL=ws://127.0.0.1:8765
uv run --no-sync python examples/native_websocket_ndjson.py \
  examples/data/native_websocket_ndjson.json | cat
```

The sample emits totals of 20.0 and 60.0 before the connection closes.
Use a distinct state directory per deployed job. The project runner uses
its configured checkpoint interval and managed state path. A live
WebSocket cannot replay input after a process failure, so the example
requests best-effort delivery.

## Source settings

Put the Arrow fields in `sources[].schema` in the graph input's order.
The connector decodes text and binary WebSocket messages as NDJSON using
that schema. Each message must contain at least one object. A missing
nullable field becomes null. An unknown field, missing required field,
or incompatible value fails the batch. Numbers in integer fields must
use integer notation and fit the declared type. TLS verification is
enabled by default. Resolve the endpoint using the `url` secret slot.

| Option             | Default | Effect                                                       |
| ------------------ | ------: | ------------------------------------------------------------ |
| `max_frame_bytes`  |   1 MiB | Bounds one WebSocket frame and the assembled message.        |
| `max_batch_rows`   |   8,192 | Bounds the decoded rows in one admitted batch.               |
| `max_batch_bytes`  |   8 MiB | Bounds the decoded Arrow buffers in one admitted batch.      |
| `batch_linger_ms`  |       0 | Waits up to 1,000 ms from the first held frame when enabled. |
| `insecure`         |   false | Disables peer verification when explicitly selected.         |

The connector reads on demand and stops reading when downstream applies
backpressure. With zero linger, it preserves one message per batch. A
positive linger is allowed for projects composed of row-local append
expressions with disabled watermarks on the binding. A full batch flushes
at the first row, byte, or time boundary. When the next whole message
would exceed a batch boundary, it starts the next batch. At most one such
message is decoded ahead of a full pending batch. An admitted batch
precedes the terminal event on its source edge.

For windows, keep zero linger and choose the existing
`bounded_out_of_orderness` project watermark policy. Its delay and
interval are expressed in milliseconds. The convenience Python iterable
has its own default one-microsecond offset and ordered-arrival validation.
Choose and verify the intended finality when moving a window to the
project-owned transport. [Watermark policy reference](../streaming-guide.md#watermark-policies)

## Output and deployment

The sink encodes one bounded batch at a time and writes it before
accepting the next batch. It emits null fields explicitly. The option
`max_encoded_bytes` defaults to 64 MiB and is checked before writing.
The pipe reader controls backpressure. A closed reader fails the write.
Keep logs on stderr and run one owning NDJSON sink per process. A
process interruption during a write can leave an incomplete final line.

The original `websocket/2.0.0` identity continues to support
schema inference and its original queue modes. To deploy the fixed
path, opt in on one job with a separate state directory and output
consumer. Compare delivered rows and lag with the prior configuration.
Switch back by restarting the prior configuration and recording the
cutover position. Live input between connections can be lost under
the best-effort contract.
