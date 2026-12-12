# Kafka connector

[Documentation](../../README.md) / [Connectors](README.md) / Kafka

Consume assigned partitions with exact offset positioning. The sink supports
Kafka transactions with a dedicated compacted epoch ledger.

Identity: `calc-flow-connectors/kafka/2.0.0`.

Use [16_kafka_source.py](../../../examples/16_kafka_source.py) to read orders
into Parquet, or [22_kafka_sink.py](../../../examples/22_kafka_sink.py) to write
calculated totals to Kafka. Both compose `pipe(order_totals)` with Python
operators and export a stream project before adding connector bindings.

## Finite Kafka history

Use a wheel built with `--features connector-kafka` to collect a bounded
history from named partitions. Each start offset is inclusive. Opening a
collection records each partition's last stable offset (LSO) and excludes
that position and newer records from the result.

```python
import calc_flow as cf
import pyarrow as pa

schema = pa.schema([pa.field("order_id", pa.int64(), nullable=False)])
orders = cf.table_input("orders", schema=schema)
program = cf.Program(
    "recent-orders",
    mode="batch",
    outputs={"ids": orders.select("order_id")},
)

history = cf.io.kafka_history_source(
    "127.0.0.1:9092", "orders", start_offsets={0: 20, 1: 0}
)
ids = program.collect({"orders": history})["ids"]
```

The input schema describes the complete JSON record value, including columns
the query projects away. Each message may hold one JSON object or multiple
newline-delimited objects. A null value, invalid JSON, or message outside
the configured row or byte budget fails collection. `max_batch_rows` defaults
to 8,192, and `max_batch_bytes` defaults to 8 MiB and applies to both the
Kafka value and the decoded Arrow batch. The collection's own result budgets
still apply. A binding accepts at most 64 explicitly named partitions. For a
total order, collect the result and call Arrow's `Table.sort_by` with a
deterministic tiebreaker. The finite connector plan does not accept a
SQL `ORDER BY` stage.

The scan uses explicit assignment and `read_committed`. It skips aborted
transactions, ignores consumer group commits, and fails if a start is outside
the broker's retained committed interval or the frozen range becomes
unavailable before a full scan completes. Every collection opens a fresh
cut. This is one cut per partition, with no atomic cross-partition snapshot.

Cancelling collection drops the active asynchronous configuration request
and prevents queued scans and offset lookups from starting. A synchronous
librdkafka metadata lookup that has already started can take up to its
two-second timeout to finish. The worker checks for cancellation before
requesting further offsets or fetching more records.

Use an existing topic with effective `cleanup.policy=delete`. The connection
must be allowed to read the topic and describe its configuration
(`DescribeConfigs`), and its identity and delete-only cleanup policy must stay stable throughout
the scan. Use trusted brokers and producers with bounded Kafka record batches.
librdkafka can decompress transport batches before Calc Flow receives the
individual values. The connector's row and byte limits apply to values and
Arrow batches delivered to Calc Flow.

Rust and data-only projects use connector `calc-flow-connectors/kafka/2.0.0`,
format `json/1`, and an exact binding schema. Set the `bootstrap_servers`,
`topic`, and `start_offsets` options, with partition IDs as canonical decimal
object keys. Project bindings also support the existing Kafka TLS and SASL
options, with the password supplied through the `sasl_password` secret slot.
This source supports collection. Use a separate write operation to publish
its result.

## Python source example

Run [16_kafka_source.py](../../../examples/16_kafka_source.py).
`build_project` assigns partition `0` of `calc-flow-example-orders` and
selects the JSON codec. `run` waits for two delivered rows before draining
the continuous job, then verifies Parquet totals `[20.0, 60.0]` and prints
at-least-once delivery.

Both the command-line entry point and imported functions default to
`127.0.0.1:9092`. Set `CALC_FLOW_KAFKA_BOOTSTRAP` to select another broker.
The broker and sample topic must be prepared even when using the default.

Build a Python wheel with `--features connector-kafka`, retaining the
default file connector for local input/output. Follow the
[shared environment preparation](README.md#prepare-the-python-environment)
before the service commands below.

Start a disposable single-broker KRaft service. The listener configuration
matches the examples' default bootstrap address; the replication settings
allow Kafka's transaction and consumer-offset topics on this one broker:

```bash
docker run --rm -d --name calc-flow-example-kafka \
  -p 127.0.0.1:9092:9092 \
  -e KAFKA_NODE_ID=1 \
  -e KAFKA_PROCESS_ROLES=broker,controller \
  -e KAFKA_LISTENERS=PLAINTEXT://:9092,CONTROLLER://:9093 \
  -e KAFKA_ADVERTISED_LISTENERS=PLAINTEXT://127.0.0.1:9092 \
  -e KAFKA_LISTENER_SECURITY_PROTOCOL_MAP=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT \
  -e KAFKA_CONTROLLER_LISTENER_NAMES=CONTROLLER \
  -e KAFKA_CONTROLLER_QUORUM_VOTERS=1@localhost:9093 \
  -e KAFKA_INTER_BROKER_LISTENER_NAME=PLAINTEXT \
  -e KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR=1 \
  -e KAFKA_TRANSACTION_STATE_LOG_REPLICATION_FACTOR=1 \
  -e KAFKA_TRANSACTION_STATE_LOG_MIN_ISR=1 \
  apache/kafka:3.9.0
```

Wait for broker readiness in `docker logs calc-flow-example-kafka`, then
prepare the topic and run the Python consumer:

```bash
docker exec calc-flow-example-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic calc-flow-example-orders --partitions 1 --replication-factor 1
docker exec -i calc-flow-example-kafka /opt/kafka/bin/kafka-console-producer.sh --bootstrap-server localhost:9092 --topic calc-flow-example-orders < examples/data/orders.jsonl
export CALC_FLOW_KAFKA_BOOTSTRAP=127.0.0.1:9092
uv run --no-sync python examples/16_kafka_source.py
```

The source assigns partition `0`, starts at `earliest`, and decodes one JSON
object per message. The example requests at-least-once delivery. Run the
producer once; rerunning only the consumer uses a fresh checkpoint directory
and reads the same retained records. Do not add unrelated messages to this
demo topic. The graph and JSON codec share an explicit `id`, `quantity`,
`price` schema; the calculation casts quantity to `float64` before multiplying.
The transactional write example below uses separate target and ledger topics.

## Ready-message batching

Kafka sources emit one batch per message by default. To opt in, set
`options.max_messages_per_batch` to an integer from 2 through 1024 in a
compiled stream project. Omit it or set it to `1` for single-message polling.
The opt-in requires all of the following:

- A nonempty list of explicitly assigned non-negative partitions in
  `options.partitions`. With multiple partitions, reachable outputs may
  request at most at-least-once delivery.
- Matching nonempty exact Arrow field lists in `options.schema` and the
  source binding's `schema`.
- The `earliest` offset reset policy, which is the default. A run restored
  before its first committed data cursor starts from the earliest retained offset.
- `"watermark": {"policy": "disabled"}` on the source binding and a graph
  composed of row-local append expressions. Project preflight checks this
  before the connector opens.

For single-message delivery across multiple partitions, the source resolves
every partition's starting offset before emitting data. It uses
`options.auto_offset_reset` to select the earliest or latest offsets and reports
idleness while a broker is temporarily unavailable. The first cursor includes
partitions that have yet to deliver a message. A saved cursor resumes from its
explicit offsets.

The source waits for the first message using its normal poll timeout and
then polls only for immediately available messages. A group is bounded by
the message count, `options.max_batch_rows`, and `options.max_batch_bytes`.
The connector byte bound accounts for the Arrow array memory size of
each message decoded on its own. Groups also obey the compiled project's
ingress row and byte limits, using the runtime's batch byte estimate.
With fixed JSON decoding, a ready group can share one Arrow RecordBatch
across messages. Individual decoding handles groups close to a limit and
locates any invalid message so the source can emit the valid prefix.
A record that fits on its own but would exceed the current group's row or
byte bound becomes the first record of the next group.

With batching enabled, each source batch has `topic` and `messages` metadata.
For example, `"messages": [[0, 42, 2], [0, 43, 0]]` describes two Kafka
records in delivery order. Each entry carries its partition, offset, and
decoded row count, including zero-row records. This shape also applies to
groups of one. With the default limit, the attributes are `topic`,
`partition`, and `offset`.

Messages stay in offset order within each partition. Interleaving between
partitions depends on availability and can change on replay. The cursor
records the next offset for every assigned partition, including idle ones,
and advances its sequence once per admitted message. A deferred record or
fatal poll or decode error leaves that partition's cursor at its last admitted
position. The source emits any valid prefix before surfacing the failure.
Recovery seeks to each saved offset, including after cancellation, and fails
if an offset is outside its partition's retained range. Without a saved
cursor, each partition starts at its earliest retained offset.

Changing `max_messages_per_batch` or the partition list changes the project
fingerprint. Enable batching or change the assignment using a new checkpoint
lineage and replay the required input.
`KafkaSourceConfig::from_options` and standalone Rust factory open methods
accept limits up to one. Use a compiled project binding for higher limits.

## Fixed-schema JSON decoding

The Kafka source uses the JSON Lines decoder when `fixed_json_schema` is
omitted or `false`. With an explicit `options.schema`, that decoder checks
that the payload's inferred field set equals the declared field set.

To decode directly against a fixed Arrow schema, set `fixed_json_schema` to
the JSON boolean `true` in `sources[].options` alongside `format` and `schema`.

```json
{
  "format": "json",
  "fixed_json_schema": true,
  "schema": [
    {"name": "id", "data_type": "int64", "nullable": false},
    {"name": "label", "data_type": "string", "nullable": true}
  ]
}
```

The opt-in requires `"format": "json"` and a nonempty `options.schema` with
unique field names. If `sources[].schema` is declared, project compilation
requires it to match the same fields, types, nullability, and ordering.
The wire format identity is
`{"name": "json", "version": "1"}`.

Each Kafka record value must contain at least one JSON object and fit
`max_batch_rows` and `max_batch_bytes`. Omitted nullable fields become null.
Unknown fields and missing or null required fields fail decoding.
JSON numbers for integer columns must use integer notation and fit the declared
type. Record decode errors report the topic, partition, and offset.

Project source bindings and Rust callers using `KafkaSourceFactory` can
select this option. `KafkaSourceConfig::from_options` and direct `KafkaSource`
constructors use the legacy decoder for `json`. Kafka sinks reject the option.

## Consumer fetch queue tuning

For a high-throughput compiled source, set these fields in the source's
`options` alongside its bootstrap servers, topic and explicit schema:

```json
{
  "format": "json",
  "fixed_json_schema": true,
  "max_messages_per_batch": 1024,
  "fetch.queue.backoff.ms": 50,
  "queued.max.messages.kbytes": 65536
}
```

Ready-message batching still requires explicit partitions, matching schemas,
disabled watermarks, and a row-local append graph. Fetch queue options are also
available for ordinary consumers opened through `KafkaSourceFactory`.

`fetch.queue.backoff.ms` accepts 0–300,000 ms. Dropping the backoff can increase
the fetch request rate and CPU usage. `queued.max.messages.kbytes` accepts
1–2,097,151 KiB and sets the prefetch queue threshold per consumer. Responses may
exceed the threshold. Omitting either field leaves its librdkafka default in
effect (1,000 ms and 65,536 KiB, respectively, with librdkafka 2.12.1).
Changing project options changes the checkpoint fingerprint. Use a new
checkpoint lineage when switching an existing project to this configuration.

## Confluent-wire Avro source

Set `options.format` to `"avro"` with an exact stream source binding schema.
Copy the same field list to `options.schema`. Omit the separate project
binding `format` selector. The source accepts one Avro record per Kafka
message and looks up its writer schema through the registry. Merge these
fields into the Kafka source options.

```json
{
  "format": "avro",
  "schema": [
    {"name": "id", "data_type": "int64", "nullable": false},
    {"name": "region", "data_type": "string", "nullable": true}
  ],
  "schema_registry": {
    "url": "https://registry.example.com",
    "record_name": "events.Order",
    "authentication": "bearer",
    "defaults": {"region": null}
  }
}
```

For bearer authentication, map the source binding's
`secrets.schema_registry_bearer_token` to a secret reference. Anonymous access
is the default. The registry uses HTTPS with system trust, with anonymous
HTTP available on literal loopback. The registry client uses its own
connection and credentials. Kafka's TLS and SASL options configure the
broker connection independently.

This beta accepts the five-byte Confluent value envelope with version
byte zero and a positive big-endian registry schema ID. The registered
schema must be a flat record with the configured Avro fullname and at
most 64 fields. Writer fields match by name and Arrow columns appear in
the binding order. Supported scalar mappings are Avro `boolean` to Arrow
`bool`, `int` to `int32` or `int64`, `long` to `int64`,
`float` to `float32`, `double` to `float64`, and `string` to `string`.
A two-branch union containing `null` requires a nullable Arrow field.
Both union orders are supported. Primitive names may be strings or objects
such as `{"type": "long"}`, including inside a union. The decoder consumes
and discards extra admitted scalar fields, including Avro `bytes`.
A missing projected field requires an explicit typed reader default in `schema_registry.defaults`.
Writer defaults only describe writer fields. Each string reader default
is limited to 1,024 bytes.

The connector validates the complete record before emitting data or advancing
its cursor. Invalid framing, incompatible fields, unknown schema IDs,
registry errors, and trailing bytes fail at the topic, partition, and offset.
Lookup requests have a five-second deadline, a 64 KiB response limit, and a
source-local cache of up to 32 compiled writer schemas. The wire limit is
8 MiB or the configured batch byte limit, whichever is lower. The binding
accepts one Kafka message per batch. Tombstones, containers, schema references,
logical types, Avro sinks, and ready-message batching are outside this beta.

## TLS and SASL

Kafka bindings default to `"security_protocol": "plaintext"`. Set it to
`"ssl"`, `"sasl_plaintext"`, or `"sasl_ssl"` for secured brokers. TLS modes
can set `"ssl_ca_location"` to a trusted CA bundle path; without it,
librdkafka uses its default trust configuration. SASL modes require
`"sasl_mechanism"` (`"PLAIN"`, `"SCRAM-SHA-256"`, or `"SCRAM-SHA-512"`),
`"sasl_username"`, and the `sasl_password` secret slot. For example, add
these fields to either source or sink binding:

```json
{
  "options": {
    "security_protocol": "sasl_ssl",
    "ssl_ca_location": "/etc/ssl/certs/kafka-ca.pem",
    "sasl_mechanism": "SCRAM-SHA-512",
    "sasl_username": "calc-flow"
  },
  "secrets": {
    "sasl_password": {"resolver": "environment", "key": "CALC_FLOW_KAFKA_PASSWORD"}
  }
}
```

Keep the existing topic, format, and other required options alongside these
fields. Passwords are rejected in `options`. The factory applies the same
security settings to the source, both sink modes, and transactional ledger
recovery clients. Direct Rust constructors without a secret resolver accept
TLS and plaintext modes; use connector factories for SASL bindings. Custom
`SecretResolver` implementations used by a plaintext factory must report
secret-slot presence through `has_reference`; an unknown result fails closed.

## Protobuf payloads

Set `"format": "protobuf"` to decode one protobuf message per record value.
The format is source-only; sinks encode JSON and CSV. Three options travel
together:

- `descriptor_set`: path to a serialized `google.protobuf.FileDescriptorSet`,
  for example from `protoc --descriptor_set_out=orders.pb orders.proto`.
- `message`: the fully-qualified message name, such as `events.Order`.
- `schema`: the explicit field list every payload projects. Protobuf bytes
  carry no field names, so the schema is required for this format.

The binding format identity is `{"name": "protobuf", "version": "1"}`. Each
schema field names a scalar message field and must use the Arrow type the
protobuf kind decodes to:

| protobuf kind                 | Arrow `data_type`     |
|-------------------------------|-----------------------|
| `double`                      | `float64`             |
| `float`                       | `float32`             |
| `int32`, `sint32`, `sfixed32` | `int32`               |
| `int64`, `sint64`, `sfixed64` | `int64`               |
| `uint32`, `fixed32`           | `uint32`              |
| `uint64`, `fixed64`           | `uint64`              |
| `bool`                        | `bool`                |
| `string`                      | `string`              |
| enum                          | `string` (value name) |

Unset proto3 implicit-presence fields decode their declared default.
Explicit-presence fields (proto2, `optional`, `oneof`) decode null when the
column is nullable and fail the decode otherwise. Repeated, map, `bytes`,
and nested message fields have no flat Arrow representation and fail closed,
as do enum values unknown to the descriptor. Unknown fields on the wire stay
ignored, so a newer producer keeps decoding against an older descriptor set.
The `descriptor_set` and `message` options are rejected for the other
payload formats.

```json
{
  "sources": [{
    "binding": "input",
    "connector": {
      "provider": "calc-flow-connectors",
      "name": "kafka",
      "version": "2.0.0"
    },
    "format": {"name": "protobuf", "version": "1"},
    "options": {
      "bootstrap_servers": "127.0.0.1:9092",
      "topic": "orders",
      "partitions": [0],
      "format": "protobuf",
      "descriptor_set": "schemas/orders.pb",
      "message": "events.Order",
      "schema": [
        {"name": "id", "data_type": "int64", "nullable": false},
        {"name": "label", "data_type": "string", "nullable": false}
      ]
    }
  }]
}
```

Run [27_kafka_protobuf_source.py](../../../examples/27_kafka_protobuf_source.py)
for the same two-orders flow over protobuf payloads, or the connector
crate's `27_kafka_protobuf_source` example
(`cargo run -p calc-flow-connectors --example 27_kafka_protobuf_source --features file,kafka -- --consume`)
for the Rust API. Create the demo topic and produce the sample orders with
the Python example's `--produce` flag, which requires the confluent-kafka package.
The Rust example also accepts `--produce` and uses its native Kafka producer:

```bash
docker exec calc-flow-example-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic calc-flow-example-orders-proto --partitions 1 --replication-factor 1
export CALC_FLOW_KAFKA_BOOTSTRAP=127.0.0.1:9092
uv run --no-sync --with confluent-kafka python examples/27_kafka_protobuf_source.py --produce
uv run --no-sync python examples/27_kafka_protobuf_source.py
```

The example encodes the sample orders with a small demo encoder; production
producers should use generated protobuf classes. Regenerate the descriptor
set after changing `examples/data/orders.proto` with the command in that
file's header comment.

## Custom payload decoders

Set `"format": "custom"` to decode payloads with a trusted decoder
registered out of band; sinks encode JSON and CSV. The data-only `decoder`
option names the decoder's `{"name": "...", "version": "..."}` identity, and
the binding format identity is `{"name": "custom", "version": "1"}`. The
`decoder` option is rejected for the other payload formats. Option
validation stays data-only: an unregistered decoder identity fails the
source at open time, so register decoders before starting the job.

```json
{
  "sources": [{
    "binding": "input",
    "connector": {
      "provider": "calc-flow-connectors",
      "name": "kafka",
      "version": "2.0.0"
    },
    "format": {"name": "custom", "version": "1"},
    "options": {
      "bootstrap_servers": "127.0.0.1:9092",
      "topic": "orders",
      "partitions": [0],
      "format": "custom",
      "decoder": {"name": "pipe-orders", "version": "1"},
      "schema": [
        {"name": "id", "data_type": "int64", "nullable": false},
        {"name": "label", "data_type": "string", "nullable": false}
      ]
    }
  }]
}
```

Rust transports implement `calc_flow::FormatDecoder` and register through
`KafkaDecoderRegistry`, either shared into the trusted registry or added to
the source factory with `KafkaSourceFactory::with_decoder`:

```rust
use std::sync::Arc;
use calc_flow::ConnectorRegistry;
use calc_flow_connectors::{
    KafkaDecoderRegistry, register_kafka_connectors_with_decoders,
};

let decoders = KafkaDecoderRegistry::default();
decoders.register(Arc::new(MyDecoder))?;
let mut registry = ConnectorRegistry::new();
register_kafka_connectors_with_decoders(&mut registry, decoders)?;
```

The connector crate's `28_kafka_custom_decoder` example
(`cargo run -p calc-flow-connectors --example 28_kafka_custom_decoder --features file,kafka -- --consume`)
registers a pipe-delimited decoder and consumes a prepared topic.

Python applications register a callable taking the payload `bytes` and
returning a `pyarrow.RecordBatch` or `pyarrow.Table`; the wrapper enforces
the explicit schema and the decode bounds:

```python
runtime.register_kafka_decoder(
    name="pipe-orders", version="1", function=decode_pipe_orders
)
```

With a nonempty `schema` option, Python decoder output must satisfy the
source's complete `SourceSchema::Exact` contract:

- Field count, order, names, and Arrow types must match the declaration.
  The wrapper does not cast or reorder columns.
- Callback field nullability may differ from the declaration. Valid output
  is normalized to the declared `nullable` flags. Actual NULL values in a
  declared non-nullable column fail decoding before any output from that
  message is returned, including NULLs in later chunks of a Table. Declared
  nullable columns accept NULLs in a valid Arrow result; a result that
  violates its own Arrow schema still fails import.
- Schema and field metadata follow the source's declared schema. The
  `ArrowFieldSpec` declarations carry no metadata, so this replaces callback
  schema and field metadata with empty metadata.

With `schema` omitted or empty, the wrapper preserves the callback's
imported schema, including nullability and schema and field metadata.
In both cases, the callback's Table or RecordBatch remains unchanged;
normalization reuses its Arrow columns without modifying their values.
Kafka assigns the separate `Batch.metadata` envelope with the topic,
partition, message offset, and source sequence.

A zero-row RecordBatch or Table is valid, including a Table whose Arrow C
stream contains a schema and no record batches. The wrapper retains that
schema, creates a zero-row record batch when needed, and applies the same
schema validation, metadata rules, and row/byte decode bounds. An empty
result with the wrong schema still fails. Zero-column results that contain
rows retain their row count and remain subject to the decode bounds.

A successful empty result consumes the Kafka message and returns a zero-row
data event. Its cursor records the next offset for that partition and
advances the source sequence; consumption continues with later messages.
Reopening the source with that cursor resumes after the consumed message
in that partition. A decode failure reports the topic, partition, and
offset and returns no successful data event for that message. Durable
restart uses managed checkpoints under the shared
[recovery ownership rules](README.md#recovery-ownership).

Run [28_kafka_custom_decoder.py](../../../examples/28_kafka_custom_decoder.py)
after producing the text sample with the console producer:

```bash
docker exec calc-flow-example-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic calc-flow-example-orders-pipe --partitions 1 --replication-factor 1
printf '1|2|10.0\n2|3|20.0\n' | docker exec -i calc-flow-example-kafka /opt/kafka/bin/kafka-console-producer.sh --bootstrap-server localhost:9092 --topic calc-flow-example-orders-pipe
export CALC_FLOW_KAFKA_BOOTSTRAP=127.0.0.1:9092
uv run --no-sync python examples/28_kafka_custom_decoder.py
```

## Python sink example

Run [22_kafka_sink.py](../../../examples/22_kafka_sink.py) after starting the
broker above. It generates three local Parquet rows, composes order totals,
filters the zero-quantity third order, and writes two rows to Kafka. It does
not depend on the source example or its orders topic.

Create an empty destination topic and a dedicated, single-partition ledger
whose only cleanup policy is `compact`. Then run and read the committed output:

```bash
docker exec calc-flow-example-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic calc-flow-example-totals --partitions 1 --replication-factor 1
docker exec calc-flow-example-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic calc-flow-example-totals-ledger --partitions 1 --replication-factor 1 --config cleanup.policy=compact
export CALC_FLOW_KAFKA_BOOTSTRAP=127.0.0.1:9092
uv run --no-sync python examples/22_kafka_sink.py
docker exec calc-flow-example-kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:9092 --topic calc-flow-example-totals --from-beginning --max-messages 1 --timeout-ms 10000 --consumer-property isolation.level=read_committed
```

The sink encodes the two rows as one Kafka message containing two JSON Lines
objects. Expect `(id, total) = (1, 20.0), (2, 60.0)`; JSON field order is not
significant. `--max-messages 1` counts Kafka messages, not JSON rows.
`read_committed` reads the committed transaction. The Python script checks
two delivered rows and `exactly_once` effective delivery after ledger preflight.

The script leaves topic data intact and removes its local inputs/checkpoints.
Each invocation uses a new temporary lineage and pipeline identity, so running
it again appends another message; it does not resume the earlier job. Use an
empty destination for this readback check, or recreate the disposable broker
and topics for a fresh demo. Keep a stable state root and sink identity for
[durable recovery](README.md#recovery-ownership); retain the ledger for that
lineage and do not share it with unrelated sinks.

## Clean up

After the examples complete, stop the disposable demo service:

```bash
docker stop calc-flow-example-kafka
```

The `--rm` option removes its container data on stop; the setup above can
recreate it.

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
      "name": "kafka",
      "version": "2.0.0"
    },
    "format": {"name": "json", "version": "1"},
    "options": {
      "bootstrap_servers": "127.0.0.1:9092",
      "topic": "orders",
      "partitions": [0, 1],
      "auto_offset_reset": "earliest",
      "format": "json"
    },
    "watermark": {
      "policy": "bounded_out_of_orderness",
      "column": "event_time",
      "delay_ms": 5000,
      "emit_interval_ms": 1000,
      "idle_timeout_ms": 30000
    }
  }],
  "sinks": [{
    "binding": "output",
    "connector": {
      "provider": "calc-flow-connectors",
      "name": "kafka",
      "version": "2.0.0"
    },
    "format": {"name": "json", "version": "1"},
    "options": {
      "bootstrap_servers": "127.0.0.1:9092",
      "topic": "totals",
      "ledger_topic": "calc-flow-totals-ledger",
      "pipeline": "orders",
      "output": "output",
      "format": "json"
    },
    "delivery": "exactly_once"
  }]
}
```

The source watermark generates `max(event_time) - 5 s` every second and marks
the source idle after 30 seconds without data. Omitting `emit_interval_ms`, or
setting it to `0`, arms no watermark timer and publishes the watermark after
every record batch that advances the observed `event_time` maximum instead. See
[stream projects](../projects.md#stream-projects-and-connector-bindings).

Within each transaction, the sink can enqueue multiple Kafka records before
waiting for delivery acknowledgments. It applies backpressure at 128 queued
records or 8 MiB of unacknowledged payload per sink. A single record larger
than the window is admitted on its own if the existing producer and epoch
limits allow it. Pre-commit waits for every delivery acknowledgment before
producing checkpoint evidence. A failed acknowledgment prevents commit.

`max_epoch_rows` and `max_epoch_bytes` still bound the staged transaction
independently of the acknowledgment window. For high-throughput workloads,
size the epoch row bound for the number of rows handled by one runner between
checkpoints.

The ledger topic must be dedicated, have exactly one partition, and use only
`cleanup.policy=compact`. Calc Flow derives the transactional ID from pipeline
and output identity; a project cannot supply it. Recovery validates the exact
prepared record bytes, target topic, wire format, and Arrow schema identity,
then checks the committed epoch marker before replay. Older project
checkpoints that omitted the prepared segment can still settle an epoch
whose marker matches the durable evidence. A canonical empty segment can
be reconstructed from its checksum. Replay of a nonempty uncommitted
epoch requires the prepared bytes. Older markers lack the
topic and schema identity and cannot authenticate a recovery attempt. Reconcile
the pending epoch against the target topic and durable checkpoint before
starting a fresh sink identity and ledger; do not delete the old marker to
force replay.

See the [connector overview](README.md) for shared delivery, secret,
and recovery rules.
