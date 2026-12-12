# JetStream source connector

Use an existing named NATS JetStream durable pull consumer in a checkpointed
Calc Flow job. The source reads exact JSON record values directly into Arrow
and sends the broker an explicit ACK after the corresponding Calc Flow
checkpoint is durable.

The connector identity is `calc-flow-connectors/jetstream/1.0.0`. Enable
`jetstream` for Rust connectors or build a Python wheel with
`--features connector-jetstream`. Rust jobs can use
`calc_flow_connectors::jetstream_source` directly or register the factory for
stream Project bindings. Python uses the same stream Project and native
runner with managed checkpoint storage.

## Broker prerequisites

Configure the stream with Limits retention and an explicit positive
`max_msg_size` at or below the source's batch byte limit. The durable consumer
must be exclusive to the job and configured for pull delivery, DeliverAll,
explicit ACK, and `max_ack_pending=1`. Use unlimited redelivery and
`ack_wait` at or below three seconds. Deliver the full unfiltered message
value and let the connector control the one outstanding pull credit.

If the broker configures a positive pull request byte limit (`max_bytes` in
the consumer API), it must cover the effective `max_batch_bytes` plus 4,096
bytes for protocol metadata. A positive pull request expiry limit
(`max_expires` in the consumer API) must allow at least five seconds for
checkpoint recovery. The source checks both limits when it opens.

The source accepts one JSON object or a sequence of newline-delimited JSON
objects in each broker message. All records must match the exact Arrow
schema. A message is one checkpoint position. Pack multiple rows in one
message when the publisher wants higher throughput under the single pending
credit.

The connector accepts one outstanding message at a time. With periodic
checkpoints alone, the next message waits for the next durable checkpoint.
The default Python Project interval is 30 seconds. Choose an interval that
matches your storage and latency requirements or explicitly await
`job.trigger_checkpoint_async()` when the application observes progress.
The [JetStream benchmark](../../../benchmarks/connectors/jetstream_source/README.md)
triggers a checkpoint for every delivered message of 128 rows.

## Project source options

| Option            | Meaning                                                    |
| ----------------- | ---------------------------------------------------------- |
| `server`          | One `nats://` or `tls://` endpoint without credentials      |
| `stream`          | Existing JetStream stream                                  |
| `consumer`        | Existing durable pull consumer                             |
| `tls_ca`          | Optional CA bundle for the TLS endpoint                     |
| `max_batch_rows`  | Maximum rows per broker message, default 1,024             |
| `max_batch_bytes` | Maximum bytes per value and Arrow batch, default 256 KiB   |

For a Project binding, declare the Arrow fields on the source. The direct
Rust constructor takes the same fields in its `schema` option. Use
`format: {"name": "json", "version": "1"}` when declaring the codec. A TLS
connection can retrieve a token from the binding's optional `token` secret
slot. The connector verifies the server certificate and does not use inline
credentials or advertised alternate endpoints.

## Recovery

The checkpoint records the stream sequence and the identities of the stream
and consumer instances. A restored reader rejects a broker ACK floor ahead
of the checkpoint and any gap in the expected retained sequences. If the
checkpoint was published just before the broker ACK, recovery waits for the
pending sequence and applies the ACK using the recovered durable position.
Terminal recovery also reconciles an outstanding ACK without starting a
data pump or delivering rows again. Keep the consumer and the broker
available until reconciliation succeeds. An unacknowledged newer message
remains eligible for redelivery on an ordinary restart.

Keep retention long enough for the oldest expected unread position and do
not replace, reset, or share the active consumer. A sink's delivery guarantee
still depends on the sink and its recovery protocol. The broker ACK covers
source durability.

## Publishing batches and choosing checkpoint timing

One outstanding message means the checkpoint interval can limit throughput.
For an existing stream on the subject `orders.created` with one non-null
Int64 field `id`, publish both rows in one broker message as follows.

```bash
printf '%s\n' '{"id":1}' '{"id":2}' |
  nats pub orders.created --jetstream --force-stdin
```

The source delivers both rows together. The job can acknowledge that position
after a periodic checkpoint. The project default is 30 seconds. A directly
constructed `StreamRuntimeConfig` defaults to 60 seconds.

To request a checkpoint sooner, call the running job after the batch has
reached the sink. A request made before delivery can cover an earlier position.

```python
async def checkpoint_after_delivery(job):
    return await job.trigger_checkpoint_async()
```

The [JetStream benchmark](../../../benchmarks/connectors/jetstream_source/README.md)
records manual and periodic checkpoint measurements separately.
