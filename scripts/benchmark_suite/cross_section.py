"""Evidence contract for the single-batch cross-section order cases."""

from __future__ import annotations

import re

from scripts.benchmark_suite.catalog import CROSS_SECTION_FAMILY

MAX_RSS_GROWTH_BYTES = 256 << 20


def validate_cross_section_sample(case: dict, sample: dict) -> None:
    if case.get("family") != CROSS_SECTION_FAMILY:
        return
    batches = sample.get("source_batches")
    if type(batches) is not int or batches != 1:
        raise ValueError("cross-section order case requires one source data batch")
    _validate_rss(sample)
    _validate_output(case, sample["correctness"])


def _validate_rss(sample: dict) -> None:
    before = sample.get("rss_before_bytes")
    peak = sample.get("rss_peak_bytes")
    if type(before) is not int or type(peak) is not int or not 0 < before <= peak:
        raise ValueError("cross-section order case requires valid peak RSS evidence")


def _validate_output(case: dict, correctness: dict) -> None:
    rows = correctness.get("rows")
    if (
        correctness.get("passed") is not True
        or type(rows) is not int
        or rows != case["rows"]
    ):
        raise ValueError(
            "cross-section output rows, order or values differ from the oracle"
        )
    digest = correctness.get("output_sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("cross-section output digest is missing or invalid")


def validate_matching_cross_section_outputs(*sides: list[list[dict]]) -> None:
    digests = {
        sample["correctness"]["output_sha256"]
        for rounds in sides
        for samples in rounds
        for sample in samples
    }
    if len(digests) != 1:
        raise ValueError("paired cross-section output digests differ")
