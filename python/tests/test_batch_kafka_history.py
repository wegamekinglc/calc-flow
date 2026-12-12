from __future__ import annotations

import pyarrow as pa

import calc_flow as cf


def test_kafka_history_projects_freeze_explicit_starts_without_opening():
    schema = pa.schema([pa.field("id", pa.int64(), nullable=False)])
    events = cf.table_input("events", schema=schema)
    program = cf.Program("history", mode="batch", outputs={"ids": events.select("id")})
    starts = {2: 7, 0: 1}
    source = cf.io.kafka_history_source("127.0.0.1:1", "fixture", start_offsets=starts)
    starts[0] = 900
    document = program.to_project(sources={"events": source})
    [binding] = document.model_dump()["sources"]
    assert binding["format"] == {"name": "json", "version": "1"}
    assert binding["connector"]["name"] == "kafka"
    assert binding["options"]["start_offsets"] == {"0": 1, "2": 7}
    runtime = cf.Runtime()
    if any(item.name == "kafka" for item in runtime.capabilities().connectors):
        runtime.compile_batch_project(document.canonical_json())
