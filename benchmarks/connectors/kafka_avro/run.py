"""Pair equivalent Kafka JSON and Avro output through the native stream job."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import itertools
import json
import os
import time
from pathlib import Path

import confluent_kafka as kafka
import fastavro
from confluent_kafka.admin import AdminClient, NewTopic

from benchmarks.connectors.kafka_ready import run as ready
from scripts.toolkit import git_output, sha256_file, write_json


def registry_call(port, method, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Content-Type": "application/vnd.schemaregistry.v1+json"}
    try:
        connection.request(method, path, json.dumps(body) if body else None, headers)
        response = connection.getresponse()
        payload = response.read(65537)
        if response.status != 200 or len(payload) > 65536:
            raise RuntimeError(f"registry returned HTTP {response.status}")
        return json.loads(payload)
    finally:
        connection.close()


def writer_schemas():
    base = {
        "type": "record",
        "name": "benchmark.Event",
        "fields": [
            {"name": "partition_id", "type": "long"},
            {"name": "record_id", "type": "long"},
        ],
    }
    evolved = {
        **base,
        "fields": [
            base["fields"][1],
            {"name": "comment", "type": ["null", "string"], "default": None},
            base["fields"][0],
        ],
    }
    return base, evolved


def register_writers(port, topic):
    writers = {}
    for schema in writer_schemas():
        subject = f"/subjects/{topic}-value/versions"
        schema_id = registry_call(
            port, "POST", subject, {"schema": json.dumps(schema)}
        )["id"]
        writer = registry_call(port, "GET", f"/schemas/ids/{schema_id}")
        writers[schema_id] = fastavro.parse_schema(json.loads(writer["schema"]))
    if len(writers) != 2:
        raise ValueError("registry did not assign two distinct writer IDs")
    return writers


def avro_bytes(row, writer):
    schema_id, schema = writer
    target = io.BytesIO(b"\x00" + schema_id.to_bytes(4, "big"))
    target.seek(5)
    fastavro.schemaless_writer(target, schema, {**row, "comment": "evolved"})
    return target.getvalue()


def decode_avro(payload, writers):
    if not payload.startswith(b"\x00") or len(payload) < 5:
        raise ValueError("independent consumer received invalid Avro framing")
    schema_id = int.from_bytes(payload[1:5], "big")
    buf = io.BytesIO(payload[5:])
    value = fastavro.schemaless_reader(buf, writers[schema_id])
    if buf.read(1):
        raise ValueError("independent Avro reader found a trailing byte")
    return {name: value[name] for name in ("partition_id", "record_id")}


def read_fixture(broker, topic, expected, deadline, decode):
    consumer = kafka.Consumer(
        {
            "bootstrap.servers": broker,
            "group.id": f"{topic}-oracle",
            "enable.auto.commit": False,
            "enable.partition.eof": True,
            "isolation.level": "read_committed",
        }
    )
    received = []
    wire_bytes = 0
    digest = hashlib.sha256()
    try:
        consumer.assign([kafka.TopicPartition(topic, 0, kafka.OFFSET_BEGINNING)])
        for message in poll_records(consumer, min(deadline, time.monotonic() + 20)):
            payload = message.value()
            wire_bytes += len(payload)
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
            received.append(decode(payload))
            if len(received) > len(expected):
                raise ValueError("unexpected extra input row")
    finally:
        consumer.close()
    if received != expected:
        raise ValueError(f"independent input verification failed for {topic}")
    return {"sha256": digest.hexdigest(), "wire_bytes": wire_bytes}


def poll_records(consumer, deadline):
    while time.monotonic() < deadline:
        message = consumer.poll(0.1)
        if message is None:
            continue
        error = message.error()
        if error is None:
            yield message
        elif error.code() == kafka.KafkaError._PARTITION_EOF:
            return
        else:
            raise RuntimeError(str(error))
    raise TimeoutError("independent consumer did not reach partition end")


def seed(broker, topic, payloads):
    settings = {"bootstrap.servers": broker}
    admin = AdminClient(settings)
    futures = admin.create_topics([NewTopic(topic, 1, 1)], operation_timeout=10)
    futures[topic].result(timeout=12)
    producer = kafka.Producer({**settings, "delivery.timeout.ms": 15000})
    errors = []

    def delivered(error, _message):
        if error:
            errors.append(str(error))

    for payload in payloads:
        producer.produce(topic, payload, partition=0, callback=delivered)
    if producer.flush(20) or errors:
        raise RuntimeError(f"fixture delivery failed: {errors[:1]}")


def seed_pair(args, values, deadline):
    baseline, candidate = args.topic + "-json", args.topic + "-avro"
    writers = register_writers(args.registry_port, candidate)
    seed(args.broker, baseline, (json.dumps(row).encode() for row in values))
    pairs = zip(values, itertools.cycle(writers.items()))
    seed(args.broker, candidate, (avro_bytes(row, writer) for row, writer in pairs))
    return {
        "json": read_fixture(args.broker, baseline, values, deadline, json.loads),
        "avro": read_fixture(
            args.broker,
            candidate,
            values,
            deadline,
            lambda value: decode_avro(value, writers),
        ),
        "schema_ids": list(writers),
    }


def paired_workers(args, expected, deadline, report):
    def arm_run(name):
        return ready.Measurement(
            args.binary,
            args.broker,
            f"{args.topic}-{name}",
            args.cpu,
            [expected],
            deadline,
        )

    json_run, avro_run = arm_run("json"), arm_run("avro")
    url = f"http://127.0.0.1:{args.registry_port}"
    arms = {
        "baseline": (json_run, "single", ()),
        "candidate": (avro_run, "avro", (url,)),
    }

    def measure(arm, tag):
        run, profile, extra = arms[arm]
        return ready.measure(run, args.output / f"{tag}-{arm}", profile, extra)

    for arm in arms:
        measure(arm, "warmup")
    for round_index in range(ready.ROUNDS):
        block = []
        report["rounds"].append(block)
        for pair_index in range(ready.PAIRS):
            order = tuple(arms)
            if (round_index + pair_index) % 2:
                order = order[::-1]
            pair = {}
            block.append(pair)
            for arm in order:
                pair[arm] = measure(arm, f"round-{round_index}-pair-{pair_index}")
                write_json(args.output / "results.json", report)


def identities(binary):
    files = [
        Path(__file__),
        Path(__file__).with_name("requirements.lock"),
        Path("crates/calc-flow-connectors/src/kafka/avro.rs"),
        Path("crates/calc-flow-connectors/src/kafka/avro/record.rs"),
        Path("crates/calc-flow-connectors/Cargo.toml"),
    ]
    return {
        **ready.identities(binary),
        **{
            str(path.relative_to(Path.cwd()))
            if path.is_absolute()
            else str(path): sha256_file(path)
            for path in files
        },
    }


def collect(args):
    began = time.monotonic()
    deadline = began + ready.BUDGET
    args.output.mkdir(parents=True)
    report = {
        "status": "incomplete",
        "profile": "confluent-wire-avro-vs-fixed-json",
        "rounds": [],
        "sha256": identities(args.binary),
        "revision": git_output(Path.cwd(), "rev-parse", "HEAD"),
        "topic": args.topic,
        "rows": ready.ROWS,
        "engine_cpu": args.cpu,
        "observer_cpus": sorted(os.sched_getaffinity(0)),
        "registry_version": args.registry_version,
        "oracle_clients": {
            "confluent_kafka": kafka.version()[0],
            "fastavro": fastavro.__version__,
        },
    }
    values = [{"partition_id": 0, "record_id": i} for i in range(ready.ROWS)]
    try:
        report["input"] = seed_pair(args, values, deadline)
        paired_workers(args, values, deadline, report)
        if time.monotonic() >= deadline or identities(args.binary) != report["sha256"]:
            raise ValueError("benchmark identities changed or deadline expired")
        report["summary"] = ready.summarize(report["rounds"])
        report["status"] = "complete"
    finally:
        report["elapsed_seconds"] = time.monotonic() - began
        write_json(args.output / "results.json", report)
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--broker", required=True)
    parser.add_argument("--registry-port", type=int, required=True)
    parser.add_argument("--registry-version", required=True)
    parser.add_argument(
        "--topic", required=True, help="fresh common topic and subject prefix"
    )
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    if int(args.cpu) in os.sched_getaffinity(0):
        raise ValueError("engine CPU and observer affinity must be disjoint")
    collect(args)


if __name__ == "__main__":
    main()
