"""Follow one versioned S3 epoch manifest and verify its part bytes and Arrow rows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import quote, urlencode

import pyarrow.parquet as pq

from benchmarks.connectors.batch_s3.fixture import request

ROWS = 8192


def header(raw: str, name: str) -> str:
    values = [
        line.partition(":")[2].strip()
        for line in raw.splitlines()
        if line.partition(":")[0].lower() == name
    ]
    if len(values) != 1 or values[0] in ("", "null"):
        raise ValueError(f"expected one supported S3 response header {name}")
    return values[0]


def read_part(bucket: str, part: dict, directory: Path, index: int) -> list[int]:
    identity = part["object"]
    version = urlencode({"versionId": identity["version_id"]})
    output = directory / f"verified-{index}.parquet"
    raw = request(
        "GET",
        f"{bucket}/{quote(part['key'])}?{version}",
        output=output,
    )
    if header(raw, "x-amz-version-id") != identity["version_id"]:
        raise ValueError("part version differs from manifest")
    if header(raw, "etag") != identity["etag"]:
        raise ValueError("part ETag differs from manifest")
    payload = output.read_bytes()
    if (
        len(payload) != identity["bytes"]
        or hashlib.sha256(payload).hexdigest() != part["sha256"]
    ):
        raise ValueError("part length or digest differs from manifest")
    table = pq.ParquetFile(output).read()
    ids = table["id"].to_pylist()
    if table["price"].to_pylist() != [value * 3 + 17 for value in ids]:
        raise ValueError("part values differ from the independent oracle")
    if len(ids) != part["rows"]:
        raise ValueError("part rows differ from the manifest")
    output.unlink()
    return ids


def verify(bucket: str, prefix: str, directory: Path) -> dict:
    key = f"{bucket}/{quote(prefix)}/epochs/{1:020}/manifest.json"
    destination = directory / "manifest.json"
    raw = request("GET", key, output=destination)
    version = header(raw, "x-amz-version-id")
    manifest = json.loads(destination.read_bytes())
    evidence = json.loads((directory / "pre_commit.json").read_bytes())
    if manifest != evidence:
        raise ValueError("the published manifest differs from the durable evidence")
    rows = [
        value
        for index, part in enumerate(manifest["parts"])
        for value in read_part(bucket, part, directory, index)
    ]
    if rows != list(range(ROWS)) or manifest["rows"] != ROWS:
        raise ValueError("the manifest did not deliver the ordered epoch")
    return {
        "manifest_version": version,
        "verified_rows": len(rows),
        "verified_parts": len(manifest["parts"]),
    }
