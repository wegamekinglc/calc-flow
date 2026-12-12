"""Verify S3 replay ranges against the final row group in the PyArrow fixture."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from benchmarks.connectors.batch_s3.run import save

RANGE = re.compile(r"bytes=(\d+)-(\d+)")


def wire_range(request: dict, version: str, object_size: int) -> tuple[int, int]:
    match = RANGE.fullmatch(request["range"] or "")
    if match is None or request["status"] != 206 or request["version_id"] != version:
        raise ValueError("recorded GET did not read a pinned object range")
    first, last = map(int, match.groups())
    if not 0 <= first <= last < object_size:
        raise ValueError("recorded GET extends beyond the original object")
    return first, last


def first_page(path: Path, group_index: int) -> int:
    group = pq.ParquetFile(path).metadata.row_group(group_index)
    return min(
        group.column(index).data_page_offset for index in range(group.num_columns)
    )


def summarize_arm(result: dict, arm: str, object_size: int) -> dict:
    version = result["fixture"]["version_id"]
    requests = [
        request
        for round_ in result["rounds"]
        for pair in round_
        for request in pair[arm]["http_requests"]
        if request["method"] == "GET"
    ]
    if not requests:
        raise ValueError(f"{arm}: no measured ranged GETs")
    first = min(wire_range(request, version, object_size)[0] for request in requests)
    return {"verified_get_requests": len(requests), "minimum_range_start": first}


def verify(directory: Path) -> None:
    result = json.loads((directory / "results.json").read_bytes())
    cursor = json.loads((directory / "checkpoint.json").read_bytes())["payload"]
    expected_group, offset = divmod(
        result["parameters"]["cut_rows"], result["parameters"]["rows_per_group"]
    )
    if result["status"] != "complete" or (
        cursor["row_group"],
        cursor["row_in_group"],
    ) != (
        expected_group,
        offset,
    ):
        raise ValueError(
            "the measured profile has an invalid checkpoint or is incomplete"
        )
    fixture = result["fixture"]
    if cursor["key"] != fixture["key"] or cursor["version_id"] != fixture["version_id"]:
        raise ValueError("the checkpoint names a different object version")
    original = directory / "original.parquet"
    start = first_page(original, expected_group)
    arms = {
        arm: summarize_arm(result, arm, original.stat().st_size)
        for arm in ("linear", "seek")
    }
    if (
        arms["seek"]["minimum_range_start"] < start
        or arms["linear"]["minimum_range_start"] >= start
    ):
        raise ValueError("measured range starts do not prove direct row-group seek")
    save(
        directory / "verified-ranges.json",
        {
            "checked_profile_git_sha": result["environment"]["git_sha"],
            "pyarrow_final_group_first_data_page_offset": start,
            "checkpoint_row_group": expected_group,
            "checkpoint_row_in_group": offset,
            "verified_arms": arms,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    verify(parser.parse_args().profile)


if __name__ == "__main__":
    main()
