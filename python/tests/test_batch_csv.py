from __future__ import annotations

import asyncio

import pyarrow as pa
import pytest

import calc_flow as cf


def _csv_program(*columns: str) -> cf.Program:
    source = cf.table_input(
        "records",
        schema=pa.schema(
            [
                pa.field("id", pa.int64(), nullable=False),
                pa.field("message", pa.string(), nullable=False),
            ]
        ),
    )
    return cf.Program(
        "local-csv", mode="batch", outputs={"selected": source.select(*columns)}
    )


def test_csv_preserves_quoted_newline_across_input_buffers(tmp_path):
    source = tmp_path / "records.csv"
    field = "a" * 9000 + '\ntext with "quotes" and a comma,'
    source.write_bytes(
        ('id,message\r\n1,"' + field.replace('"', '""') + '"\r\n2,last').encode()
    )
    descriptor = cf.io.csv_source(source, max_batch_rows=1, max_batch_bytes=16_384)
    program = _csv_program("message", "id")

    async def collect():
        sources = {"records": descriptor}
        result = program.collect_async(sources)
        sources.clear()
        return await result

    table = asyncio.run(collect())["selected"]
    assert table.column_names == ["message", "id"]
    assert table.to_pylist() == [
        {"message": field, "id": 1},
        {"message": "last", "id": 2},
    ]


def test_csv_bounds_records_even_when_the_long_column_is_not_selected(tmp_path):
    source = tmp_path / "records.csv"
    source.write_text("id,message\n1," + "a" * 8_192 + "\n", encoding="utf-8")
    with pytest.raises(cf.ExecutionError, match="CSV record exceeds max_batch_bytes"):
        _csv_program("id").collect(
            {"records": cf.io.csv_source(source, max_batch_bytes=4_096)}
        )


@pytest.mark.parametrize("contents", ["", "id,message\r\n"])
def test_csv_empty_result_has_the_declared_schema(tmp_path, contents):
    source = tmp_path / "records.csv"
    source.write_text(contents, encoding="utf-8")
    output = _csv_program("message").collect({"records": cf.io.csv_source(source)})[
        "selected"
    ]
    assert output.num_rows == 0
    assert output.schema == pa.schema(
        [pa.field("message", pa.string(), nullable=False)]
    )


def test_csv_rejects_header_field_order_before_yielding_results(tmp_path):
    source = tmp_path / "records.csv"
    source.write_text("message,id\n1,unexpected\n", encoding="utf-8")
    with pytest.raises(cf.ExecutionError, match="CSV header"):
        _csv_program("id").collect({"records": cf.io.csv_source(source)})


def test_csv_accepts_headerless_input_and_project_round_trip(tmp_path):
    source = tmp_path / "records.csv"
    source.write_text("10,first\n20,second\n", encoding="utf-8")
    program = _csv_program("id")
    doc = program.to_project(
        sources={"records": cf.io.csv_source(source, header=False)}
    )
    assert doc.model_dump()["sources"][0]["format"] == {"name": "csv", "version": "1"}
    runtime = cf.Runtime()
    plan = runtime.compile_batch_project(doc.canonical_json())
    assert plan.collect()["output"].to_pydict() == {"id": [10, 20]}


@pytest.mark.parametrize(
    "options", [None, cf.RunOptions(datafusion=cf.DataFusionConfig(batch_size=1024))]
)
def test_csv_publishes_and_verifies_a_parquet_file(tmp_path, options):
    source = tmp_path / "records.csv"
    target = tmp_path / "selected.parquet"
    source.write_text("id,message\n1,first\n2,second\n", encoding="utf-8")
    program = _csv_program("id")
    sources = {"records": cf.io.csv_source(source)}
    sinks = {"selected": cf.io.parquet_sink(target)}
    runtime = cf.Runtime()

    async def publish():
        receipt = await program.write_async(
            sources, sinks, operation_id="csv-test", runtime=runtime, options=options
        )
        project = program.to_project(
            runtime, sources=sources, sinks=sinks, options=options
        )
        reloaded = runtime.compile_batch_project(project.canonical_json())
        recovered = await reloaded.verify_async("csv-test")
        assert recovered["content_digest"] == receipt["content_digest"]

    asyncio.run(publish())
    import pyarrow.parquet as pq

    assert pq.read_table(target).to_pydict() == {"id": [1, 2]}


def test_csv_partial_frame_retains_one_quoted_lookahead(tmp_path):
    path = tmp_path / "partial.csv"
    rows = [f'{i},"{"x" * 580}\nquoted"' for i in range(18)]
    path.write_text("id,message\n" + "\r\n".join(rows), encoding="utf-8")
    source = cf.io.csv_source(path, max_batch_rows=5, max_batch_bytes=1024)
    result = _csv_program("id").collect({"records": source})["selected"]
    assert result["id"].to_pylist() == list(range(18))


def test_export_rejects_unproven_portability():
    options = cf.RunOptions(
        portability=cf.PortabilityRequest(
            comparison="final_relation", history="event_window", cutoff="closed_window"
        )
    )
    with pytest.raises(cf.CompileError, match="portability"):
        _csv_program("id").to_project(options=options)
