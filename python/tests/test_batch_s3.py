"""Live, opt-in coverage of the native S3 binding through Python project compilation."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from urllib.parse import quote, urlencode

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import calc_flow as cf
from benchmarks.connectors.batch_s3.fixture import request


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


@pytest.mark.skipif(
    not os.environ.get("CALC_FLOW_S3_TEST_FIXTURE"),
    reason="requires an isolated versioned S3 fixture and the connector-s3 build",
)
def test_compiled_stream_s3_writes_the_pinned_rows(tmp_path: Path) -> None:
    binding = json.loads(Path(os.environ["CALC_FLOW_S3_TEST_FIXTURE"]).read_bytes())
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
