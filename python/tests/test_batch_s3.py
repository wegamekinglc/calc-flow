"""Live, opt-in coverage of the native S3 binding through Python project compilation."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from urllib.parse import quote, urlencode

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import calc_flow as cf
from benchmarks.connectors.batch_s3.fixture import SCHEMA, put, request
from benchmarks.connectors.batch_s3.probe import Handler, proxy


def _project(binding: dict[str, str]) -> dict:
    return {
        "format_version": 3,
        "id": "batch_s3",
        "name": "batch_s3",
        "runtime": {"mode": "batch", "options": {"max_rows": 16}},
        "graph": {
            "name": "batch_s3",
            "nodes": [
                {
                    "id": "selected",
                    "operator": {"kind": "expression", "select": ["id"]},
                },
            ],
        },
        "sources": [
            {
                "binding": "input",
                "connector": {
                    "provider": "calc-flow-connectors",
                    "name": "s3",
                    "version": "1.0.0",
                },
                "format": {"name": "parquet", "version": "1"},
                "schema": [
                    {"name": "id", "data_type": "int64", "nullable": False},
                    {"name": "payload", "data_type": "string", "nullable": False},
                ],
                "options": {
                    **{
                        key: binding[key]
                        for key in ("endpoint", "bucket", "key", "version_id")
                    },
                    "max_batch_rows": 2,
                    "max_batch_bytes": 1024,
                },
                "secrets": {
                    "access_key_id": {
                        "resolver": "environment",
                        "key": "S3_TEST_ACCESS_KEY_ID",
                    },
                    "secret_access_key": {
                        "resolver": "environment",
                        "key": "S3_TEST_SECRET_ACCESS_KEY",
                    },
                },
            }
        ],
    }


@pytest.mark.skipif(
    not os.environ.get("CALC_FLOW_S3_TEST_FIXTURE"),
    reason="requires an isolated versioned S3 fixture and the connector-s3 build",
)
def test_batch_s3_keeps_pinned_version_after_overwrite() -> None:
    binding = json.loads(Path(os.environ["CALC_FLOW_S3_TEST_FIXTURE"]).read_bytes())
    document = _project(binding)
    plan = cf.Runtime().compile_batch_project(json.dumps(document))
    assert {name: table.to_pydict() for name, table in plan.collect().items()} == {
        "output": {"id": list(range(8))}
    }


@pytest.mark.skipif(
    not os.environ.get("CALC_FLOW_S3_TEST_FIXTURE"),
    reason="requires the connector-s3 build",
)
def test_runtime_capabilities_include_finite_s3() -> None:
    available = cf.Runtime().capabilities().connectors
    (s3,) = [item for item in available if item.name == "s3"]
    assert (s3.provider, s3.version, s3.kind) == (
        "calc-flow-connectors",
        "1.0.0",
        "both",
    )
    assert s3.formats == ("parquet",)
    assert s3.finite_read and not s3.finite_write
    assert s3.capabilities.snapshot
    assert s3.capabilities.replay == "replayable_exact"
    assert s3.options_schema["version_id"] == "string"
    assert s3.options_schema["multipart_threshold_bytes"] == "u64"


def test_runtime_capabilities_include_file_metadata() -> None:
    (file,) = [
        item for item in cf.Runtime().capabilities().connectors if item.name == "file"
    ]
    assert file.kind == "both" and file.finite_read and file.finite_write
    assert file.capabilities.replay == "replayable_exact"
    assert "json" in file.formats
    assert "arrow_ipc" in file.finite_read_formats
    assert "arrow_ipc" not in file.stream_read_formats
    assert "header" in file.finite_read_options_schema
    assert file.finite_write_formats == ("parquet",)
    assert file.finite_write_options_schema["max_row_group_bytes"] == "u64"
    assert "max_row_group_bytes" not in file.options_schema


def test_runtime_capabilities_include_http_metadata_when_enabled() -> None:
    available = cf.Runtime().capabilities().connectors
    for stream in (item for item in available if item.name == "http"):
        assert (stream.kind, stream.finite_read, stream.finite_write) == (
            "source",
            False,
            False,
        )
        assert stream.capabilities.polling
        assert stream.capabilities.delivery == "best_effort"


def _stream_project(binding: dict[str, str], tmp_path: Path) -> dict:
    document = _project(binding)
    document["runtime"] = {"mode": "stream", "options": {}}
    document["sources"][0]["options"]["max_batch_bytes"] = 65_536
    document["sources"][0]["watermark"] = {"policy": "disabled"}
    document["sinks"] = [
        {
            "binding": "output",
            "connector": {
                "provider": "calc-flow-connectors",
                "name": "file",
                "version": "2.0.0",
            },
            "format": {"name": "parquet", "version": "1"},
            "options": {"path": str(tmp_path), "output": "results"},
            "delivery": "exactly_once",
        }
    ]
    document["state"] = {"root": str(tmp_path / "state"), "retention": 2}
    return document


@pytest.mark.skipif(
    not os.environ.get("CALC_FLOW_S3_TEST_FIXTURE"),
    reason="requires an isolated versioned S3 fixture and the connector-s3 build",
)
def test_compiled_stream_s3_writes_the_pinned_rows(tmp_path: Path) -> None:
    binding = json.loads(Path(os.environ["CALC_FLOW_S3_TEST_FIXTURE"]).read_bytes())
    document = _stream_project(binding, tmp_path)
    plan = cf.Runtime().compile_stream_project(json.dumps(document))

    async def run() -> None:
        job = await cf.StreamingRunner(plan).start_async()
        try:
            result = await asyncio.wait_for(job.wait_async(), 30)
            assert result.state == "completed", tuple(
                error.message for error in result.errors
            )
        finally:
            await job.cancel_async()

    asyncio.run(run())
    parts = sorted((tmp_path / "results").rglob("*.parquet"))
    ids = [value for part in parts for value in pq.read_table(part)["id"].to_pylist()]
    assert ids == list(range(8))


@pytest.mark.skipif(
    not os.environ.get("CALC_FLOW_S3_TEST_FIXTURE"),
    reason="requires a versioned S3 fixture and the connector-s3 build",
)
@pytest.mark.parametrize("segment", ["plain", "10%", "中文", "a~b"])
def test_compiled_project_publishes_an_s3_parquet_manifest(
    tmp_path: Path, segment: str
) -> None:
    fixture = json.loads(Path(os.environ["CALC_FLOW_S3_TEST_FIXTURE"]).read_bytes())
    document = _project(fixture)
    document["runtime"] = {"mode": "stream", "options": {}}
    document["sources"][0]["options"]["max_batch_bytes"] = 65_536
    document["sources"][0]["watermark"] = {"policy": "disabled"}
    prefix = f"project-smoke/{segment}/{tmp_path.parent.name}/{tmp_path.name}"
    document["sinks"] = [
        {
            "binding": "output",
            "connector": document["sources"][0]["connector"],
            "format": {"name": "parquet", "version": "1"},
            "options": {
                "bucket": fixture["bucket"],
                "endpoint": fixture["endpoint"],
                "prefix": prefix,
                "lineage": "project-smoke",
            },
            "secrets": document["sources"][0]["secrets"],
            "delivery": "exactly_once",
        }
    ]
    document["state"] = {"root": str(tmp_path / "state"), "retention": 2}

    async def run() -> None:
        plan = cf.Runtime().compile_stream_project(json.dumps(document))
        job = await cf.StreamingRunner(plan).start_async()
        try:
            result = await asyncio.wait_for(job.wait_async(), 30)
            assert result.state == "completed", tuple(
                error.message for error in result.errors
            )
        finally:
            await job.cancel_async()

    asyncio.run(run())
    asyncio.run(run())  # Reopen the durable epoch and read its exact object keys.
    manifest_path = tmp_path / "manifest.json"
    request(
        "GET",
        f"{fixture['bucket']}/{quote(prefix)}/epochs/{1:020}/manifest.json",
        output=manifest_path,
    )
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["rows"] == 8
    ids = []
    for index, part in enumerate(manifest["parts"]):
        query = urlencode({"versionId": part["object"]["version_id"]})
        downloaded = tmp_path / f"{index}.parquet"
        request(
            "GET",
            f"{fixture['bucket']}/{quote(part['key'])}?{query}",
            output=downloaded,
        )
        ids.extend(pq.ParquetFile(downloaded).read()["id"].to_pylist())
    assert ids == list(range(8))


@pytest.mark.skipif(
    not os.environ.get("CALC_FLOW_S3_TEST_FIXTURE"),
    reason="requires a versioned S3 fixture and the connector-s3 build",
)
def test_compiled_project_opts_into_multipart_staging(tmp_path: Path) -> None:
    fixture = json.loads(Path(os.environ["CALC_FLOW_S3_TEST_FIXTURE"]).read_bytes())
    values = [chr(ord("a") + row) * (1024 * 1024) for row in range(6)]
    schema = pa.schema([pa.field("payload", pa.string(), nullable=False)])
    input_file = tmp_path / "input.parquet"
    pq.write_table(
        pa.Table.from_arrays([pa.array(values)], schema=schema),
        input_file,
        compression=None,
    )
    document = _project(fixture)
    document["runtime"] = {"mode": "stream", "options": {}}
    document["graph"]["nodes"][0]["operator"]["select"] = ["payload"]
    document["sources"] = [
        {
            "binding": "input",
            "connector": {
                "provider": "calc-flow-connectors",
                "name": "file",
                "version": "2.0.0",
            },
            "format": {"name": "parquet", "version": "1"},
            "watermark": {"policy": "disabled"},
            "options": {
                "path": str(input_file),
                "format": "parquet",
                "max_batch_rows": 6,
                "max_batch_bytes": 16 * 1024 * 1024,
                "schema": [
                    {"name": "payload", "data_type": "string", "nullable": False}
                ],
            },
        }
    ]
    prefix = f"multipart-smoke/中文~10%/{tmp_path.parent.name}/{tmp_path.name}"
    document["sinks"] = [
        {
            "binding": "output",
            "connector": {
                "provider": "calc-flow-connectors",
                "name": "s3",
                "version": "1.0.0",
            },
            "format": {"name": "parquet", "version": "1"},
            "options": {
                "bucket": fixture["bucket"],
                "endpoint": fixture["endpoint"],
                "prefix": prefix,
                "lineage": "multipart-smoke",
                "multipart_part_bytes": 5 * 1024 * 1024,
                "multipart_threshold_bytes": 5 * 1024 * 1024 + 1,
            },
            "secrets": {
                "access_key_id": {
                    "resolver": "environment",
                    "key": "S3_TEST_ACCESS_KEY_ID",
                },
                "secret_access_key": {
                    "resolver": "environment",
                    "key": "S3_TEST_SECRET_ACCESS_KEY",
                },
            },
            "delivery": "exactly_once",
        }
    ]
    document["state"] = {"root": str(tmp_path / "state"), "retention": 2}

    async def run() -> None:
        plan = cf.Runtime().compile_stream_project(json.dumps(document))
        job = await cf.StreamingRunner(plan).start_async()
        try:
            result = await asyncio.wait_for(job.wait_async(), 30)
            assert result.state == "completed", tuple(
                error.message for error in result.errors
            )
        finally:
            await job.cancel_async()

    asyncio.run(run())
    asyncio.run(run())
    manifest_path = tmp_path / "manifest.json"
    request(
        "GET",
        f"{fixture['bucket']}/{quote(prefix)}/epochs/{1:020}/manifest.json",
        output=manifest_path,
    )
    manifest = json.loads(manifest_path.read_bytes())
    (part,) = manifest["parts"]
    assert part["object"]["etag"].endswith('-2"')
    query = urlencode({"versionId": part["object"]["version_id"]})
    downloaded = tmp_path / "part.parquet"
    request(
        "GET", f"{fixture['bucket']}/{quote(part['key'])}?{query}", output=downloaded
    )
    assert pq.ParquetFile(downloaded).read()["payload"].to_pylist() == values


def test_finite_s3_cannot_publish_local_receipt(tmp_path: Path) -> None:
    runtime = cf.Runtime()
    if not any(
        item.name == "s3" and item.finite_read
        for item in runtime.capabilities().connectors
    ):
        pytest.skip("requires connector-s3")
    doc = _project(
        {
            "endpoint": "http://127.0.0.1:9000",
            "bucket": "records",
            "key": "in.parquet",
            "version_id": "v1",
        }
    )
    doc["sinks"] = [
        {
            "binding": "output",
            "connector": {
                "provider": "calc-flow-connectors",
                "name": "file",
                "version": "2.0.0",
            },
            "format": {"name": "parquet", "version": "1"},
            "delivery": "best_effort",
            "options": {"path": str(tmp_path / "out.parquet")},
        }
    ]
    with pytest.raises(cf.ConfigError, match="local file snapshot"):
        runtime.compile_batch_connector_project(json.dumps(doc))


@pytest.mark.parametrize(
    ("name", "read_only", "write_only"),
    [
        ("mysql", "cursor_columns", "max_epoch_rows"),
        ("postgresql", "publication", "append_statement_rows"),
        ("clickhouse", "read_format", "retry_deduplicated"),
        ("kafka", "descriptor_set", "ledger_topic"),
    ],
)
def test_stream_options_are_directional(name, read_only, write_only):
    enabled = {item.name: item for item in cf.Runtime().capabilities().connectors}
    if name not in enabled:
        pytest.skip(f"{name} disabled")
    item = enabled[name]
    assert read_only in item.stream_read_options_schema
    assert write_only not in item.stream_read_options_schema
    assert read_only not in item.stream_write_options_schema
    assert write_only in item.stream_write_options_schema
    if name == "kafka":
        assert {"protobuf", "custom"} <= set(item.stream_read_formats)
        assert set(item.stream_write_formats) == {"json", "csv"}


def _global_program(operation: str, mode: str) -> cf.Program:
    source = cf.table_input("input", schema=SCHEMA)
    budget = cf.StateBudget(16, 8 << 20)
    if operation == "sort":
        result = source.sort(
            [cf.SortKey("payload")],
            spec=cf.SortSpec.bounded_source(budget, sequence_by=["id"]),
        )
    else:
        result = source.distinct(
            ["payload"], spec=cf.DistinctSpec.bounded_source(budget)
        )
    return cf.Program("batch_s3", mode=mode, outputs={"output": result})


def _global_project(binding: dict[str, str], root: Path, operation: str) -> dict:
    program = _global_program(operation, "stream")
    document = _stream_project(binding, root)
    document["graph"] = program.to_project().model_dump()["graph"]
    return document


def _global_input(tmp_path: Path, *, empty: bool) -> tuple[dict[str, str], Path]:
    fixture = json.loads(Path(os.environ["CALC_FLOW_S3_TEST_FIXTURE"]).read_bytes())
    table = pa.table(
        {"id": [4, 2, 1, 3, 5, 0], "payload": ["b", "a", "c", "b", "a", "d"]},
        schema=SCHEMA,
    )
    path = tmp_path / "source.parquet"
    pq.write_table(
        table.slice(0, 0) if empty else table,
        path,
        row_group_size=3,
        use_dictionary=False,
    )
    key = f"global/{tmp_path.name}.parquet"
    target = f"{fixture['bucket']}/{key}"
    version = put(target, path)
    # The latest version has a different row count.
    replacement = tmp_path / "replacement.parquet"
    pq.write_table(table.slice(0, 1), replacement)
    put(target, replacement)
    return {**fixture, "key": key, "version_id": version}, path


def _assert_final(root: Path, operation: str, path: Path) -> None:
    expected = _global_program(operation, "batch").collect(
        {"input": pq.ParquetFile(path).read()}
    )["output"]
    parts = sorted((root / "results").glob("epoch=*/*.parquet"))
    tables = [pq.ParquetFile(path).read() for path in parts]
    actual = pa.concat_tables(tables)
    assert actual.schema == expected.schema
    if operation == "distinct":
        # DISTINCT has no ordering guarantee.
        assert actual.sort_by("payload").equals(expected.sort_by("payload"))
    else:
        assert actual.equals(expected)


async def _finish(runner: cf.StreamingRunner) -> None:
    job = await runner.start_async()
    try:
        result = await asyncio.wait_for(job.wait_async(), 15)
        assert result.state == "completed", result.errors
        assert sum(s["delivered_batches"] for s in job.status()["sinks"].values()) == 1
    finally:
        await job.cancel_async()


def _runner(document: dict) -> cf.StreamingRunner:
    return cf.StreamingRunner(cf.Runtime().compile_stream_project(json.dumps(document)))


@pytest.mark.skipif(
    not os.environ.get("CALC_FLOW_S3_TEST_FIXTURE"),
    reason="requires an isolated versioned S3 fixture and the connector-s3 build",
)
@pytest.mark.parametrize("operation", ["sort", "distinct"])
@pytest.mark.parametrize("empty", [False, True])
def test_pinned_s3_global_matches_batch(
    tmp_path: Path, operation: str, empty: bool
) -> None:
    binding, path = _global_input(tmp_path, empty=empty)
    document = _global_project(binding, tmp_path, operation)
    asyncio.run(_finish(_runner(document)))
    _assert_final(tmp_path, operation, path)


def _pause_second_group(path: Path, monkeypatch):
    column = pq.ParquetFile(path).metadata.row_group(1).column(0)
    start = f"bytes={column.data_page_offset}-"
    blocked, release = threading.Event(), threading.Event()
    forward = Handler.do_GET

    def hold(handler: Handler) -> None:
        if handler.headers.get("Range", "").startswith(start) and not release.is_set():
            blocked.set()
            if not release.wait(15):
                handler.send_error(504)
                return
        forward(handler)

    monkeypatch.setattr(Handler, "do_GET", hold)
    return blocked, release


async def _interrupt(runner, binding, stop, blocked, release):
    job = await runner.start_async()
    try:
        assert await asyncio.to_thread(blocked.wait, 10)
        assert await asyncio.wait_for(job.trigger_checkpoint_async(), 5) == 1
        if stop == "remove":
            query = urlencode({"versionId": binding["version_id"]})
            await asyncio.to_thread(
                request, "DELETE", f"{binding['bucket']}/{binding['key']}?{query}"
            )
            release.set()
            outcome = await asyncio.wait_for(job.wait_async(), 10)
            assert outcome.state == "failed", outcome
        elif stop == "shutdown":
            outcome = await asyncio.wait_for(job.shutdown_async(), 10)
            assert outcome.state == "failed", outcome
        else:
            outcome = await asyncio.wait_for(job.cancel_async(), 10)
            assert outcome.state == "cancelled", outcome
        assert outcome.completed_epoch == 1
        assert all(s["delivered_batches"] == 0 for s in job.status()["sinks"].values())
    finally:
        release.set()
        await job.cancel_async()


@pytest.mark.skipif(
    not os.environ.get("CALC_FLOW_S3_TEST_FIXTURE"),
    reason="requires an isolated versioned S3 fixture and the connector-s3 build",
)
@pytest.mark.parametrize("operation", ["sort", "distinct"])
@pytest.mark.parametrize("stop", ["cancel", "remove", "shutdown"])
def test_pinned_s3_global_requires_the_complete_object(
    tmp_path, operation, stop, monkeypatch
):
    binding, path = _global_input(tmp_path, empty=False)
    blocked, release = _pause_second_group(path, monkeypatch)
    with proxy(binding["endpoint"]) as observer:
        document = _global_project(
            {**binding, "endpoint": observer.endpoint}, tmp_path, operation
        )
        asyncio.run(_interrupt(_runner(document), binding, stop, blocked, release))
        (manifest,) = (tmp_path / "state").rglob("epoch-1.json")
        cursor = json.loads(manifest.read_bytes())["sources"]["input"]["cursor"][
            "payload"
        ]
        assert (cursor["version_id"], cursor["row_group"], cursor["row_in_group"]) == (
            binding["version_id"],
            1,
            0,
        )
        assert not list((tmp_path / "results").glob("epoch=*/*.parquet"))
        if stop == "remove":
            with pytest.raises(cf.StreamingRuntimeError, match="open failed"):
                asyncio.run(_finish(_runner(document)))
            assert not list((tmp_path / "results").glob("epoch=*/*.parquet"))
            return
        asyncio.run(_finish(_runner(document)))
        _assert_final(tmp_path, operation, path)


@pytest.mark.parametrize("connector", ["file", "http"])
def test_finite_batch_support_and_polling_do_not_prove_stream_boundedness(
    tmp_path, connector
):
    available = {item.name: item for item in cf.Runtime().capabilities().connectors}
    if connector not in available:
        pytest.skip(f"{connector} disabled")
    definition = {"endpoint": "", "bucket": "", "key": "", "version_id": ""}
    document = _global_project(definition, tmp_path, "distinct")
    source = document["sources"][0]
    source["connector"] = {
        "provider": "calc-flow-connectors",
        "name": connector,
        "version": available[connector].version,
    }
    if connector == "file":
        assert available[connector].finite_read
        source["options"] = {
            "path": str(tmp_path / "absent.parquet"),
            "format": "parquet",
        }
        source["secrets"] = {}
    else:
        assert available[connector].capabilities.polling
        source["options"] = {"poll_interval_ms": 500}
        source["format"] = {"name": "json", "version": "1"}
        source["secrets"] = {
            "url": {"resolver": "environment", "key": "UNRESOLVED_HTTP_URL"}
        }
        document["sinks"][0]["delivery"] = "best_effort"
    with pytest.raises(cf.StreamingRuntimeError, match="source_boundedness_unproved"):
        asyncio.run(_finish(_runner(document)))
    assert not (tmp_path / "results").exists()
