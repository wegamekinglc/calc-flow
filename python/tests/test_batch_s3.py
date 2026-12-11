"""Live, opt-in coverage of the native S3 binding through Python project compilation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import calc_flow as cf


@pytest.mark.skipif(
    not os.environ.get("CALC_FLOW_S3_TEST_FIXTURE"),
    reason="requires an isolated versioned S3 fixture and the connector-s3 build",
)
def test_batch_s3_keeps_pinned_version_after_overwrite() -> None:
    binding = json.loads(Path(os.environ["CALC_FLOW_S3_TEST_FIXTURE"]).read_bytes())
    document = {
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
    plan = cf.Runtime().compile_batch_project(json.dumps(document))
    assert {name: table.to_pydict() for name, table in plan.collect().items()} == {
        "output": {"id": list(range(8))}
    }
