"""Create a versioned Parquet fixture on an isolated loopback S3 service."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess  # nosec B404
import uuid
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.toolkit import require_executable

SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64(), nullable=False),
        pa.field("payload", pa.string(), nullable=False),
    ]
)
ROWS_PER_GROUP = 8192
GROUPS = 8
ROWS = ROWS_PER_GROUP * GROUPS
PAYLOAD_BYTES = 768
SEED = 837
CREDENTIAL_NAMES = ("S3_TEST_ACCESS_KEY_ID", "S3_TEST_SECRET_ACCESS_KEY")
VERSIONING = (
    '<VersioningConfiguration xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
    "<Status>Enabled</Status></VersioningConfiguration>"
)


def curl_config() -> str:
    keys = [os.environ[key] for key in CREDENTIAL_NAMES]
    if any(re.fullmatch(r"[a-zA-Z0-9]+", key) is None for key in keys):
        raise ValueError("test service credentials must be alphanumeric")
    return f'user = "{keys[0]}:{keys[1]}"\n'


def checked_endpoint() -> str:
    endpoint = os.environ["S3_TEST_ENDPOINT"].rstrip("/")
    parsed = urlsplit(endpoint)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1":
        raise ValueError("fixture service must bind plain HTTP to 127.0.0.1")
    if endpoint != f"http://127.0.0.1:{parsed.port}":
        raise ValueError(
            "fixture endpoint must be a loopback origin with an explicit port"
        )
    return endpoint


def request(method: str, path: str, *body: str, output: Path | None = None) -> str:
    command = [
        require_executable("curl"),
        "--silent",
        "--show-error",
        "--fail",
        "--max-time",
        "30",
        "--aws-sigv4",
        "aws:amz:us-east-1:s3",
        *(["--head"] if method == "HEAD" else ["--request", method]),
        "--config",
        "-",
        "--dump-header",
        "-",
        "--output",
        str(output) if output is not None else os.devnull,
        *body,
        f"{checked_endpoint()}/{path}",
    ]
    # The fixed curl action uses only the loopback test server and generated keys.
    result = subprocess.run(  # nosec B603  # nosemgrep
        command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
        input=curl_config(),
        text=True,
        capture_output=True,
        check=True,
        timeout=35,
    )
    return result.stdout


def fixture(path: Path, base: int, *, wide: bool) -> None:
    # Fixed random bytes make the selected payload representative across both arms.
    generator = random.Random(SEED)  # nosec B311
    alphabet = bytes(33 + (value % 94) for value in range(256))
    with pq.ParquetWriter(
        path, SCHEMA, compression="snappy", use_dictionary=False
    ) as writer:
        for group in range(GROUPS if wide else 1):
            count = ROWS_PER_GROUP if wide else 8
            first = base + group * ROWS_PER_GROUP
            if wide:
                data = generator.randbytes(count * PAYLOAD_BYTES).translate(alphabet)
                offsets = pa.array(
                    range(0, (count + 1) * PAYLOAD_BYTES, PAYLOAD_BYTES),
                    type=pa.int32(),
                )
                payload = pa.Array.from_buffers(
                    pa.string(), count, [None, offsets.buffers()[1], pa.py_buffer(data)]
                )
            else:
                value = ("x" * 4096) if base == 0 else "replacement"
                payload = pa.array([value] * count)
            writer.write_batch(
                pa.record_batch(
                    [pa.array(range(first, first + count)), payload], schema=SCHEMA
                )
            )


def put(path: str, source: Path) -> str:
    headers = request("PUT", path, "--header", "Expect:", "--upload-file", str(source))
    versions = [
        line.partition(":")[2].strip()
        for line in headers.splitlines()
        if line.lower().startswith("x-amz-version-id:")
    ]
    if len(versions) != 1 or versions[0] in ("", "null"):
        raise RuntimeError("S3 service did not assign an immutable object version")
    return versions[0]


def populate(
    output: Path,
    *,
    wide: bool,
    after_original: Callable[[dict[str, str]], None] | None = None,
) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    bucket = f"calc-flow-test-{uuid.uuid4().hex[:16]}"
    key = "parquet/records.parquet"
    object_path = f"{bucket}/{quote(key)}"
    request("PUT", bucket)
    request("PUT", f"{bucket}?versioning", "--data-binary", VERSIONING)
    original = output / "original.parquet"
    replacement = output / "replacement.parquet"
    fixture(original, 0, wide=wide)
    fixture(replacement, 100_000, wide=False)
    version = put(object_path, original)
    binding = {
        "endpoint": checked_endpoint(),
        "bucket": bucket,
        "key": key,
        "version_id": version,
    }
    if after_original is not None:
        after_original(binding.copy())
    removed_version = put(object_path, replacement)
    latest = put(object_path, replacement)
    if len({version, removed_version, latest}) != 3:
        raise RuntimeError("overwriting the fixture did not produce distinct versions")
    request("DELETE", f"{object_path}?{urlencode({'versionId': removed_version})}")
    return {
        **binding,
        "removed_version_id": removed_version,
        "latest_version_id": latest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binding = populate(args.output, wide=False)
    (args.output / "fixture.json").write_text(
        json.dumps(binding) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
