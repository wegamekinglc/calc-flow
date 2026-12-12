# Kafka JSON and Confluent Avro benchmark

The same optimized native worker reads 1,024 one-partition Kafka values from
Redpanda and returns the same two signed 64-bit Arrow fields through the same
compiled streaming graph, checkpoint policy, and CSV sink. The control uses
one exact-schema JSON message per batch. The candidate uses two alternating
Confluent writer schema IDs. The second writer reorders the projected fields
and adds a nullable string. The benchmark captures first visibility,
verified drain, worker CPU time and peak RSS. A separate Python librdkafka
client reads both topics through their partition end and fastavro checks the
Avro values against their schemas from the real registry. Each worker's CSV
is then verified in full against the same expected ordered rows.

The profile uses one warmup per arm and two fixed rounds of ten alternating
pairs. Its 600-second acquisition budget includes fixture generation,
independent readback, warmups, startup, verified drain and cleanup. Build
and broker startup are outside that budget. The complete benchmark suite
runs at 06:00 and 18:00 Asia/Shanghai. It retains raw JSON, CSV, and logs
for 30 days.

Use Python 3.13 on Linux x86-64 with the hash-pinned independent dependencies,
an empty Redpanda v25.3.8 loopback broker, and its Schema Registry.

```bash
python -m pip install --require-hashes -r benchmarks/connectors/kafka_avro/requirements.lock
CARGO_TARGET_DIR=target/kafka-avro-build CARGO_PROFILE_RELEASE_LTO=off \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo build --release --locked \
  -p calc-flow-connectors --features kafka --example kafka_ready_benchmark
taskset -c 21 python -m benchmarks.connectors.kafka_avro.run \
  --binary target/kafka-avro-build/release/examples/kafka_ready_benchmark \
  --broker 127.0.0.1:19118 --registry-port 19618 --registry-version v25.3.8 \
  --topic cf-avro-fresh --cpu 16 --output target/kafka-avro-benchmark/profile
```

## Local release result

Redpanda v25.3.8 ran on CPUs 14–15, the worker on CPU 16, and the observer
on CPU 21. The optimized build took 370.84 seconds with cold dependencies
for the new feature combination. The complete acquisition took 32.65
seconds. Exact output verification passed for all 40 measured workers and
both warmups. The measured workers delivered 40,960 rows in total.

| Median or fixture metric    | Fixed-schema JSON | Confluent Avro |
|-----------------------------|------------------:|---------------:|
| First visible output        |         548.91 ms |      557.03 ms |
| Verified drain              |         720.84 ms |      722.61 ms |
| Worker CPU                  |             40 ms |          40 ms |
| Peak worker RSS             |         53.19 MiB |      54.46 MiB |
| Kafka record value bytes    |            37,802 |         12,736 |

Paired median changes in verified drain were +0.60% and −0.46%. The intervals
were [−13.86%, +2.30%] and [−13.84%, +17.69%], so this run did not establish
a latency improvement, equivalence, or regression. Record value bytes are
the exact serialized payloads consumed by the independent client, including
Confluent framing. JSON uses the standard Python serializer's default
separators. Kafka protocol and transport overhead are outside this count.

[Raw observations and provenance](evidence/redpanda-v25.3.8-release.json)

## Review rerun

The same 20-pair profile ran against the release build of `a4cacf2c`. The
fixture and verified output hashes match the first run. The acquisition
took 29.93 seconds and the incremental build took 8.52 seconds. All 40
measured workers delivered and verified 1,024 rows each.

| Median                       | Fixed-schema JSON | Confluent Avro |
|-----------------------------|------------------:|---------------:|
| First visible output        |         542.72 ms |      546.33 ms |
| Verified drain              |         605.76 ms |      610.19 ms |
| Worker CPU                  |             40 ms |          40 ms |
| Peak worker RSS             |         54.45 MiB |      55.73 MiB |

The two paired median changes in verified drain were −0.41% and −0.29%,
with intervals of [−13.76%, +17.75%] and [−0.60%, +1.89%]. The paired
latency result was inconclusive.

[Raw review rerun and provenance](evidence/redpanda-v25.3.8-release-reviewed.json)
