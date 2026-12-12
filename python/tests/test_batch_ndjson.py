from __future__ import annotations

import json

import pyarrow as pa
import pytest

import calc_flow as cf


def _program(*columns: str) -> cf.Program:
    records = cf.table_input(
        "records",
        schema=pa.schema(
            [
                pa.field("id", pa.int64(), nullable=False),
                pa.field("memo", pa.large_string(), nullable=True),
            ]
        ),
    )
    return cf.Program(
        "finite-ndjson", mode="batch", outputs={"output": records.select(*columns)}
    )


def test_ndjson_reads_a_record_across_buffer_boundaries(tmp_path):
    path = tmp_path / "input.ndjson"
    text = "y" * 9000 + '\ntext with "quotes" and unicode 字'
    line = json.dumps({"memo": text, "id": 1}, ensure_ascii=False)
    path.write_bytes((line + '\r\n \r\n{"id": 2}').encode("utf-8"))
    table = _program("memo", "id").collect(
        {"records": cf.io.ndjson_source(path, max_batch_rows=1, max_batch_bytes=16384)}
    )["output"]
    assert table.schema == pa.schema(
        [
            pa.field("memo", pa.large_string()),
            pa.field("id", pa.int64(), nullable=False),
        ]
    )
    assert table.to_pydict() == {"memo": [text, None], "id": [1, 2]}


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        ('{"id": 1, "unexpected": 2}', "unknown field"),
        ('{"id": 1, "memo": null, "memo": "duplicate"}', "duplicate field"),
        ('{"id": null}', "required field"),
        ('{"memo": "missing id"}', "required field"),
        ('{"id": 1,}', "invalid NDJSON"),
        ('{"id":\n1}', "invalid NDJSON"),
        ('{"id": 1}{"id": 2}', "invalid NDJSON"),
        ('{"id": 1.5}', "expected a JSON integer"),
        ('{"id": 9223372036854775808}', "expected a JSON integer"),
        ('{"id": 1, "memo": 2}', "does not match the declared type"),
        (r'{"id": 1, "memo": "\uD800"}', "does not match the declared type"),
        ('[1, "text"]', "invalid NDJSON"),
    ],
)
def test_ndjson_checks_complete_lines_against_the_declaration(
    tmp_path, contents, error
):
    path = tmp_path / "input.jsonl"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(cf.ExecutionError, match=error):
        _program("id").collect({"records": cf.io.ndjson_source(path)})


def test_ndjson_enforces_the_raw_line_budget_under_projection(tmp_path):
    path = tmp_path / "input.ndjson"
    path.write_text(json.dumps({"id": 1, "memo": "x" * 9000}), encoding="utf-8")
    with pytest.raises(cf.ExecutionError, match="NDJSON line exceeds max_batch_bytes"):
        _program("id").collect(
            {"records": cf.io.ndjson_source(path, max_batch_bytes=4096)}
        )


def test_ndjson_returns_typed_empty_output(tmp_path):
    path = tmp_path / "input.ndjson"
    path.write_bytes(b"\r\n  \t\n")
    table = _program("id").collect({"records": cf.io.ndjson_source(path)})["output"]
    assert table.schema == pa.schema([pa.field("id", pa.int64(), nullable=False)])
    assert table.num_rows == 0


def test_ndjson_snapshots_a_directory_and_verifies_parquet_publication(tmp_path):
    import asyncio

    import pyarrow.parquet as pq

    root = tmp_path / "source"
    root.mkdir()
    (root / "b.ndjson").write_text('{"id": 2}\n', encoding="utf-8")
    (root / "a.jsonl").write_text('{"id": 1}\n', encoding="utf-8")
    (root / "empty.ndjson").touch()
    target = tmp_path / "result.parquet"
    runtime = cf.Runtime()
    program = _program("id")
    sources = {"records": cf.io.ndjson_source(root)}
    sinks = {"output": cf.io.parquet_sink(target)}
    document = program.to_project(runtime, sources=sources, sinks=sinks)
    assert document.model_dump()["sources"][0]["format"] == {
        "name": "json",
        "version": "1",
    }

    async def publish_and_verify():
        receipt = await program.write_async(
            sources, sinks, operation_id="ndjson-publication", runtime=runtime
        )
        plan = runtime.compile_batch_connector_project(document.canonical_json())
        for path in root.iterdir():
            path.unlink()
        recovered = await plan.verify_async("ndjson-publication")
        assert recovered["content_digest"] == receipt["content_digest"]

    asyncio.run(publish_and_verify())
    assert pq.read_table(target).to_pydict() == {"id": [1, 2]}


def test_ndjson_validates_temporal_values_in_unselected_fields(tmp_path):
    records = cf.table_input(
        "records",
        schema=pa.schema(
            [
                pa.field("id", pa.int64(), nullable=False),
                pa.field("event_time", pa.timestamp("us", tz="UTC"), nullable=False),
            ]
        ),
    )
    program = cf.Program(
        "ndjson-time", mode="batch", outputs={"ids": records.select("id")}
    )
    path = tmp_path / "input.ndjson"
    sources = {"records": cf.io.ndjson_source(path)}
    path.write_text(
        '{"id": 1, "event_time": "2026-01-02T01:02:03Z"}\n', encoding="utf-8"
    )
    assert program.collect(sources)["ids"].to_pydict() == {"id": [1]}
    path.write_text('{"id": 1, "event_time": "invalid date"}\n', encoding="utf-8")
    with pytest.raises(cf.ExecutionError, match="does not match the declared type"):
        program.collect(sources)


def test_constant_projection_validates_skipped_values_and_counts_rows(tmp_path):
    records = cf.table_input(
        "records", schema=[cf.Field("id", "int64", nullable=False)]
    )
    program = cf.Program(
        "constants", mode="batch", outputs={"out": records.select(one=cf.lit(1))}
    )
    path = tmp_path / "constant.ndjson"
    source = cf.io.ndjson_source(path, max_batch_rows=2)
    path.write_text('{"id":1}\n\n{"id":2}\n{"id":3}', encoding="utf-8")
    assert program.collect({"records": source})["out"]["one"].to_pylist() == [1, 1, 1]
    path.write_text('{"id":1}\n\n{"id":"bad"}', encoding="utf-8")
    with pytest.raises(cf.ExecutionError, match="line 3"):
        program.collect({"records": source})
