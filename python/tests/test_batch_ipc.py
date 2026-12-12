from __future__ import annotations

import asyncio

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import calc_flow as cf

_SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64(), nullable=False),
        pa.field("label", pa.string(), nullable=True),
    ]
)


def _batch(ids=(), labels=(), *, schema=_SCHEMA):
    return pa.record_batch([list(ids), list(labels)], schema=schema)


def _file(path, *batches, schema=_SCHEMA, compression=None):
    options = pa.ipc.IpcWriteOptions(compression=compression)
    with (
        path.open("wb") as output,
        pa.ipc.new_file(output, schema, options=options) as writer,
    ):
        for batch in batches:
            writer.write_batch(batch)


def _program(*columns: str) -> cf.Program:
    source = cf.table_input("records", schema=_SCHEMA)
    return cf.Program(
        "local-ipc", mode="batch", outputs={"selected": source.select(*columns)}
    )


def test_ipc_projects_past_empty_record_batches_and_publishes(tmp_path):
    path = tmp_path / "rows.arrow"
    target = tmp_path / "output.parquet"
    _file(
        path,
        _batch(),
        _batch((1, 2), ("first", None)),
        _batch(),
        _batch((3,), ("end",)),
    )
    program = _program("label", "id")
    sources = {"records": cf.io.ipc_source(path, max_batch_rows=2)}
    expected = {"label": ["first", None, "end"], "id": [1, 2, 3]}
    assert program.collect(sources)["selected"].to_pydict() == expected

    receipt = asyncio.run(
        program.write_async(
            sources, {"selected": cf.io.parquet_sink(target)}, operation_id="ipc-file"
        )
    )
    assert receipt["rows"] == 3
    assert pq.read_table(target).to_pydict() == expected


@pytest.mark.parametrize("with_empty_batch", [False, True])
def test_ipc_empty_file_returns_exact_projected_schema(tmp_path, with_empty_batch):
    path = tmp_path / "empty.arrow"
    _file(path, *([_batch()] if with_empty_batch else []))
    output = _program("label").collect({"records": cf.io.ipc_source(path)})["selected"]
    assert output.schema == pa.schema([_SCHEMA.field("label")])
    assert output.num_rows == 0


@pytest.mark.parametrize(
    ("rows", "bytes_limit", "error"),
    [(1, 65536, "max_batch_rows"), (100, 64, "max_batch_bytes")],
)
def test_ipc_checks_full_batch_bounds_before_projection(
    tmp_path, rows, bytes_limit, error
):
    path = tmp_path / "oversized.arrow"
    _file(path, _batch((5, 6), ("a" * 4096, "b")))
    with pytest.raises(cf.ExecutionError, match=error):
        _program("id").collect(
            {
                "records": cf.io.ipc_source(
                    path, max_batch_rows=rows, max_batch_bytes=bytes_limit
                )
            }
        )


def test_ipc_rejects_streams_and_exact_schema_mismatch(tmp_path):
    project = _program("id")
    path = tmp_path / "wrong.arrow"
    with path.open("wb") as output, pa.ipc.new_stream(output, _SCHEMA) as writer:
        writer.write_batch(_batch((3,), ("not a file",)))
    with pytest.raises(cf.ExecutionError, match="Arrow IPC file"):
        project.collect({"records": cf.io.ipc_source(path)})

    _file(path, schema=pa.schema([pa.field("id", pa.int64()), _SCHEMA.field("label")]))
    with pytest.raises(cf.ExecutionError, match="exact declared schema"):
        project.collect({"records": cf.io.ipc_source(path)})


def test_ipc_rejects_compressed_bodies(tmp_path):
    path = tmp_path / "compressed.arrow"
    _file(path, _batch((1,), ("value",)), compression="zstd")
    with pytest.raises(cf.ExecutionError, match="uncompressed"):
        _program("id").collect({"records": cf.io.ipc_source(path)})


def test_ipc_preserves_file_order_and_verifies_published_source_identity(tmp_path):
    directory = tmp_path / "inputs"
    directory.mkdir()
    target = tmp_path / "selected.parquet"
    _file(directory / "b.arrow", _batch((7,), ("second",)))
    _file(directory / "a.arrow", _batch((4,), ("first",)))
    program = _program("id")
    sources = {"records": cf.io.ipc_source(directory)}
    sinks = {"selected": cf.io.parquet_sink(target)}
    assert program.collect(sources)["selected"].column("id").to_pylist() == [4, 7]

    async def publish_and_verify():
        runtime = cf.Runtime()
        receipt = await program.write_async(
            sources, sinks, operation_id="ipc-snapshot", runtime=runtime
        )
        doc = program.to_project(runtime, sources=sources, sinks=sinks)
        assert doc.model_dump()["sources"][0]["format"] == {
            "name": "arrow_ipc",
            "version": "1",
        }
        plan = runtime.compile_batch_project(doc.canonical_json())
        recovered = await plan.verify_async("ipc-snapshot")
        assert recovered["content_digest"] == receipt["content_digest"]
        _file(directory / "c.arrow", _batch((8,), ("changed",)))
        assert await plan.verify_async("ipc-snapshot") == recovered
        with pytest.raises(cf.ExecutionError, match="different operation|conflict"):
            await plan.write_async("ipc-snapshot")

    asyncio.run(publish_and_verify())


def test_ipc_caps_footer_length_before_allocation(tmp_path):
    path = tmp_path / "malformed.arrow"
    _file(path, _batch((1,), ("row",)))
    source = path.read_bytes()
    path.write_bytes(source[:-10] + (2**31 - 1).to_bytes(4, "little") + source[-6:])
    with pytest.raises(cf.ExecutionError, match="8 MiB metadata limit"):
        _program("id").collect({"records": cf.io.ipc_source(path)})
