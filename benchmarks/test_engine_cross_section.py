from __future__ import annotations

import hashlib
import json
import struct
import sys

import pyarrow as pa
import pytest

from benchmarks.engine_cross_section import CrossSectionOrderCase, _validate_output


def _expected_columns(ordering: str) -> tuple[list[int], list[float]]:
    rows = list(range(128))
    average = [
        sum(100 + (row % 257) / 8 + (row % 64) / 8 for row in range(start, start + 64))
        / 64
        for start in (0, 64)
    ]
    if ordering == "disordered":
        rows[0], rows[1] = rows[1], rows[0]
        rows[64], rows[65] = rows[65], rows[64]
    return rows, [value for value in average for _ in range(64)]


@pytest.mark.skipif(sys.platform != "linux", reason="the RSS boundary requires procfs")
@pytest.mark.parametrize("ordering", ("canonical", "disordered"))
def test_cross_section_order_sample_uses_public_single_message_and_exact_values(
    ordering, tmp_path
):
    case = CrossSectionOrderCase(
        {"rows": 128, "ordering": ordering, "family": "cross-section-order"}, tmp_path
    )
    try:
        observed = case.sample()
        assert case.finish() == {"state": "completed"}
    finally:
        case.close()
    expected_rows, expected_values = _expected_columns(ordering)
    digest = hashlib.sha256(
        struct.pack("<128Q", *expected_rows) + struct.pack("<128d", *expected_values)
    ).hexdigest()
    assert observed["correctness"] == {
        "passed": True,
        "rows": 128,
        "output_sha256": digest,
    }
    assert observed["source_batches"] == 1
    assert observed["seconds"] > 0
    assert 0 < observed["rss_before_bytes"] <= observed["rss_peak_bytes"]
    (manifest,) = tmp_path.glob("**/*.command.json")
    command = json.loads(manifest.read_text(encoding="utf-8"))
    assert command["argv"][1:3] == ["-m", "benchmarks.engine_cross_section"]
    assert command["exit_code"] == 0


@pytest.mark.parametrize("corruption", ("order", "value", "schema"))
def test_cross_section_oracle_rejects_output_corruption(corruption):
    rows, values = _expected_columns("disordered")
    if corruption == "order":
        rows[:2] = reversed(rows[:2])
    if corruption == "value":
        values[0] += 1
    schema = pa.schema(
        [
            pa.field("sequence", pa.uint64(), nullable=corruption == "schema"),
            pa.field("value", pa.float64()),
        ]
    )
    output = pa.Table.from_arrays([rows, values], schema=schema)
    with pytest.raises(ValueError, match="schema|order|value"):
        _validate_output(output, 128, "disordered")


def test_cross_section_oracle_tolerates_roundoff_and_hashes_the_observed_values():
    rows, values = _expected_columns("canonical")
    values[0] += 1e-11
    schema = pa.schema(
        [
            pa.field("sequence", pa.uint64(), nullable=False),
            pa.field("value", pa.float64()),
        ]
    )
    output = pa.Table.from_arrays([rows, values], schema=schema)
    digest = hashlib.sha256(
        struct.pack("<128Q", *rows) + struct.pack("<128d", *values)
    ).hexdigest()

    assert _validate_output(output, 128, "canonical") == digest
