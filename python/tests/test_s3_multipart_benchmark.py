from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from benchmarks.connectors.s3_multipart_sink import run
from scripts.toolkit import sha256_file


def _worker_row(seed: int) -> bytes:
    # Follow the worker's stateful SplitMix64 sequence one word at a time.
    step = 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1
    state = seed + step
    row = bytearray()
    for _ in range(1024 * 1024 // 8):
        state = (state + step) & mask
        word = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & mask
        row.extend((word ^ (word >> 31)).to_bytes(8, "little"))
    return bytes(row)


def test_multipart_readback_checks_every_payload_byte(tmp_path, monkeypatch):
    def read_part(method: str, key: str, *, output: Path) -> str:
        assert (method, key) == ("GET", "bucket/part?versionId=v1")
        output.write_bytes(source.read_bytes())
        return 'x-amz-version-id: v1\nETag: "part"\n'

    def verify(rows: list[bytes]) -> int:
        pq.write_table(pa.table({"payload": rows}), source)
        part = {
            "key": "part",
            "rows": len(rows),
            "object": {
                "version_id": "v1",
                "etag": '"part"',
                "bytes": source.stat().st_size,
            },
            "sha256": sha256_file(source),
        }
        return run.verified_part("bucket", tmp_path, part)

    source = tmp_path / "source.parquet"
    monkeypatch.setattr(run, "request", read_part)
    rows = [_worker_row(seed) for seed in range(6)]
    assert verify(rows) == 6
    changed = rows[-1][:-1] + bytes([rows[-1][-1] ^ 1])
    for invalid in (rows[:-1], rows[::-1], [*rows[:-1], changed]):
        with pytest.raises(ValueError, match="independent oracle"):
            verify(invalid)
