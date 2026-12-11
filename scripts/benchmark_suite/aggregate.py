"""Fail-closed aggregation across every catalog shard, including failed jobs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.benchmark_suite.catalog import (
    CATALOG_FAMILIES,
    CONNECTOR_FAMILY,
    get_shard,
    shard_cases,
    shards,
)
from scripts.benchmark_suite.normalize import read_json
from scripts.benchmark_suite.refs import describe_baseline
from scripts.benchmark_suite.report import (
    build_report,
    table,
    validate_shards,
)
from scripts.benchmark_suite.validation import validate_fragment, validate_shape


def unavailable_cases(shard: dict, error: str, received: list[dict] = ()) -> list[dict]:
    expected = shard_cases(shard) if shard["family"] in CATALOG_FAMILIES else []
    fallback = [
        {
            "id": case["id"],
            "scope": case.get("scope", "unavailable"),
            "rows": case.get("rows"),
        }
        for case in received
    ]
    descriptors = {case["id"]: case for case in [*fallback, *expected]}
    if not descriptors:
        descriptors = {shard["id"]: {"id": shard["id"]}}
    return [
        {
            **case,
            "scope": case.get("scope", "unavailable"),
            "status": "error",
            "error": error,
        }
        for case in descriptors.values()
    ]


def _read_fragment(
    path: Path, base: str, head: str, rust_base: str | None = None
) -> tuple[dict | None, list[dict], list[str]]:
    try:
        report = read_json(path)
        shard = validate_shape(report)
    except (OSError, KeyError, TypeError, ValueError) as error:
        return None, [], [f"{path}: {error}"]
    report = {**report, "cases": fill_missing_cases(shard, report["cases"])}
    try:
        validate_fragment(report, base, head, rust_base)
    except (KeyError, TypeError, ValueError) as error:
        message = f"{shard['id']}: {error}"
        return (
            report,
            unavailable_cases(shard, message, report["cases"]),
            [message, *report["errors"]],
        )
    return report, report["cases"], report["errors"]


def fill_missing_cases(shard: dict, cases: list[dict]) -> list[dict]:
    if shard["family"] not in CATALOG_FAMILIES:
        return list(cases)
    received = {case["id"] for case in cases}
    return [
        *cases,
        *(
            {**case, "status": "error", "error": "case was not returned by the shard"}
            for case in shard_cases(shard)
            if case["id"] not in received
        ),
    ]


def collect(
    root: Path, base: str, head: str, rust_base: str | None = None
) -> tuple[list[dict], list[str], list[dict]]:
    cases, errors, reports = [], [], []
    for path in sorted(root.glob("**/results.json")):
        report, rows, failures = _read_fragment(path, base, head, rust_base)
        cases.extend(rows)
        errors.extend(failures)
        if report is not None:
            reports.append(report)
    expected = [shard["id"] for shard in shards()]
    received = [report["shard"]["id"] for report in reports]
    try:
        validate_shards(expected, received)
    except ValueError as error:
        errors.append(str(error))
    for name in sorted(set(expected) - set(received)):
        cases.extend(unavailable_cases(get_shard(name), "shard artifact is missing"))
    errors.extend(_duplicate_cases(cases))
    return cases, errors, reports


def _duplicate_cases(cases: list[dict]) -> list[str]:
    duplicates = [
        name
        for name, count in Counter(case["id"] for case in cases).items()
        if count > 1
    ]
    return [f"duplicate benchmark cases: {duplicates}"] if duplicates else []


def _provenance(reports: list[dict], base: str, head: str) -> str:
    rows = []
    for report in reports:
        rows.append(
            [
                report["shard"]["id"],
                _native_hash(report, "baseline"),
                _native_hash(report, "candidate"),
            ]
        )
    return "\n".join(
        [
            "## Provenance",
            "",
            f"Baseline: `{base}`. Candidate: `{head}`.",
            "",
            "Worker identities, dependency versions, raw samples and exact timing "
            "scopes are retained in the JSON artifacts. Multi-thread engine, warm "
            "and diagnostic workers use four Tokio/Polars threads and four "
            "SQL/DataFusion target partitions; explicit single-thread references "
            "use one. BLAS helpers use one thread. Legacy fixtures retain their "
            "own query configuration. "
            "Each shard compares versions on its own runner, never "
            "across hosts.",
            "",
            table(["Shard", "Base native SHA256", "Head native SHA256"], rows),
            "",
        ]
    )


def _native_hash(report: dict, side: str) -> str:
    if report["shard"]["family"] == CONNECTOR_FAMILY:
        return "per-case executable hashes" if side == "candidate" else "unpaired"
    releases = report.get("releases")
    release = releases.get(side) if isinstance(releases, dict) else None
    return (
        release.get("native_sha256", "missing")
        if isinstance(release, dict)
        else "missing"
    )


def _baseline(args: argparse.Namespace) -> tuple[str, list[str]]:
    try:
        description = describe_baseline(
            args.baseline_kind, args.baseline_ref, args.expected_base
        )
    except ValueError as error:
        return "unresolved", [f"baseline provenance: {error}"]
    return description, []


def _rust_baseline(args: argparse.Namespace) -> tuple[str | None, list[str]]:
    if args.expected_rust_base == args.expected_base:
        return None, []
    try:
        description = describe_baseline(
            "first-parent", "HEAD^", args.expected_rust_base
        )
    except ValueError as error:
        return "unresolved", [f"rust baseline provenance: {error}"]
    return description, []


def summarize(args: argparse.Namespace) -> int:
    cases, errors, reports = collect(
        args.input, args.expected_base, args.expected_head, args.expected_rust_base
    )
    baseline, baseline_errors = _baseline(args)
    rust_baseline, rust_errors = _rust_baseline(args)
    errors = [*baseline_errors, *rust_errors, *errors]
    result = build_report(cases, errors, baseline, rust_baseline)
    report = (
        result.markdown
        + "\n"
        + _provenance(reports, args.expected_base, args.expected_head)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.md").write_text(report, encoding="utf-8")
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "cases": cases,
                "errors": result.errors,
                "evidence_errors": result.evidence_errors,
                "regressions": result.regressions,
                "resource_errors": result.resource_errors,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(report, end="")
    if args.github_summary:
        if len(report.encode()) > 1_000_000:
            raise ValueError(
                "full summary exceeds the GitHub step limit; "
                "retained as artifact, never silently truncated"
            )
        with args.github_summary.open("a", encoding="utf-8") as output:
            output.write(report)
    return int(bool(result.errors))
