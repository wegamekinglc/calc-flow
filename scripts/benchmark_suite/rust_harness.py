"""Compile shared benchmark harnesses against unchanged product revisions."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.benchmark_suite.migrations import (
    BENCH_SOURCE,
    load_migrations,
    match_migration,
)
from scripts.benchmark_suite.process import ROOT
from scripts.toolkit import command_output, fingerprint_json, sha256_file, write_json

COMMON_HARNESSES = {
    "stream_join_perf": (
        Path("crates/calc-flow/benches/support/native_join_components.rs"),
        Path("crates/calc-flow/benches/support/join_locator_expiration.rs"),
    ),
    "sql_datafusion_performance": (),
}
SCHEMA = "calc-flow.common-rust-harness.v1"
# These six-case DataFusion 55 benchmarks predate native ASOF JOIN. They
# still require an exact migration but cannot compile/run the seventh case.
PRE_ASOF_SQL = frozenset(
    {
        "edeac3050279be916529bcddb23e039afba1be2afd3bfaf005cc1b973c86083b",
        "0e0a25159e20e4a1a28d5851fe15e8221c26c1e83140cc528e2bcfc7ec486579",
    }
)


def frozen_sql(target: str, original: str | None) -> bool:
    return target == "sql_datafusion_performance" and original in PRE_ASOF_SQL


def _clean_revision(source: Path) -> str:
    revision = command_output(["git", "rev-parse", "HEAD^{commit}"], cwd=source)
    status = command_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=source
    )
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or status:
        raise ValueError("common Rust harness requires a clean tracked worktree")
    return revision


def _declaration(target: str, original: str, measured: str) -> dict | None:
    if original == measured:
        return None
    matched = match_migration(load_migrations(ROOT), target, original, measured)
    if matched is None:
        raise ValueError(
            f"common {target} harness requires an exact declared workload migration"
        )
    return matched


def _support_files(target: str) -> dict[str, str]:
    files = {}
    for path in COMMON_HARNESSES[target]:
        if not (ROOT / path).exists():
            continue
        tracked = command_output(["git", "ls-files", "--", str(path)], cwd=ROOT)
        if tracked != path.as_posix():
            raise ValueError("common Rust harness support must belong to its revision")
        files[path.as_posix()] = sha256_file(ROOT / path)
    return files


@contextmanager
def common_harness(source: Path, output: Path, target: str):
    """Overlay the shared bench and its support in an exact-revision build mirror.

    Both product checkouts remain read-only. The detached clone has the same
    tracked product files and lock; only its declared benchmark files change.
    """
    if target not in COMMON_HARNESSES:
        yield source
        return
    bench = Path(BENCH_SOURCE.format(target=target))
    source = source.resolve()
    product_sha = _clean_revision(source)
    harness_sha = _clean_revision(ROOT)
    original = sha256_file(source / bench)
    measured = sha256_file(ROOT / bench)
    declaration = _declaration(target, original, measured)
    if frozen_sql(target, original):
        yield source
        return
    support_files = _support_files(target)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"{target}-", dir=output) as raw:
        mirror = Path(raw).resolve() / "source"
        command_output(
            [
                "git",
                "clone",
                "--shared",
                "--no-checkout",
                "--quiet",
                str(source),
                str(mirror),
            ]
        )
        command_output(
            [
                "git",
                "-c",
                "filter.lfs.process=",
                "-c",
                "filter.lfs.smudge=",
                "-c",
                "filter.lfs.required=false",
                "checkout",
                "--detach",
                "--quiet",
                product_sha,
            ],
            cwd=mirror,
        )
        if (
            _clean_revision(mirror) != product_sha
            or sha256_file(mirror / bench) != original
            or sha256_file(mirror / "Cargo.lock") != sha256_file(source / "Cargo.lock")
        ):
            raise ValueError(
                "owned Rust build mirror differs from the product revision"
            )
        (mirror / bench).write_bytes((ROOT / bench).read_bytes())
        for relative in support_files:
            destination = mirror / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / relative).read_bytes())
        write_json(
            output / f"build-{target}.harness.json",
            {
                "schema": SCHEMA,
                "target": target,
                "path": bench.as_posix(),
                "product_git_sha": product_sha,
                "harness_git_sha": harness_sha,
                "original_sha256": original,
                "measured_sha256": measured,
                "support_files": support_files,
                "build_source": str(mirror),
                "build_output": str(output.resolve()),
                "migration_reference": None
                if declaration is None
                else declaration["reference"],
            },
        )
        yield mirror


def _shared_targets(identity: dict) -> list[str]:
    scoped = identity["scoped_workload_fingerprints"]
    sources = identity.get("workload_identity", {})
    return [
        target
        for target in COMMON_HARNESSES
        if target in scoped
        and not frozen_sql(target, sources.get(BENCH_SOURCE.format(target=target)))
    ]


def with_measured_harness(identity: dict, output: Path) -> dict:
    """Retain original product/source provenance and attest each effective bench."""
    targets = _shared_targets(identity)
    if not targets:
        return identity
    try:
        records = {
            target: json.loads((output / f"build-{target}.harness.json").read_text())
            for target in targets
        }
    except (OSError, ValueError) as error:
        raise ValueError("missing common Rust harness attestation") from error
    return {
        **identity,
        "measured_harnesses": records,
        "measured_workload_fingerprints": {
            target: _validated_fingerprint(identity, target, record, output)
            for target, record in records.items()
        },
    }


def revalidate_measured_harness(identity: dict) -> dict:
    """Recheck persisted effective source evidence before paired acceptance."""
    targets = _shared_targets(identity)
    if not targets:
        return identity
    records = identity.get("measured_harnesses", {})
    if not isinstance(records, dict) or records.keys() != set(targets):
        raise ValueError("invalid common Rust harness attestation")
    fingerprints = {}
    for target, record in records.items():
        if not isinstance(record, dict) or not isinstance(
            record.get("build_output"), str
        ):
            raise ValueError("invalid common Rust harness attestation")
        fingerprints[target] = _validated_fingerprint(
            identity, target, record, Path(record["build_output"])
        )
    if fingerprints != identity.get("measured_workload_fingerprints"):
        raise ValueError("invalid common Rust harness attestation")
    return identity


def _validated_fingerprint(
    identity: dict, target: str, record: object, output: Path
) -> str:
    bench = BENCH_SOURCE.format(target=target)
    if not isinstance(record, dict):
        raise ValueError("invalid common Rust harness attestation")
    expected = {
        "schema": SCHEMA,
        "target": target,
        "path": bench,
        "product_git_sha": identity["git_sha"],
        "original_sha256": identity["workload_identity"][bench],
        "build_output": str(output.resolve()),
    }
    if any(
        record.get(key) != value for key, value in expected.items()
    ) or not _matches_harness_build(record, target, bench, output):
        raise ValueError("invalid common Rust harness attestation")
    declaration = _declaration(
        target, record["original_sha256"], record["measured_sha256"]
    )
    reference = None if declaration is None else declaration["reference"]
    if record.get("migration_reference") != reference:
        raise ValueError("invalid common Rust harness attestation")
    return fingerprint_json(
        {bench: record["measured_sha256"], **record.get("support_files", {})}
    )


def _matches_harness_build(record: dict, target: str, bench: str, output: Path) -> bool:
    return (
        record.get("harness_git_sha") == _clean_revision(ROOT)
        and record.get("measured_sha256") == sha256_file(ROOT / bench)
        and record.get("support_files", {}) == _support_files(target)
        and _owned_build_path(record.get("build_source"), output, target)
    )


def _owned_build_path(raw: object, output: Path, target: str) -> bool:
    if not isinstance(raw, str):
        return False
    path = Path(raw).resolve()
    return (
        path.name == "source"
        and path.parent.name.startswith(f"{target}-")
        and path.parent.parent == output.resolve()
    )


def with_harness_migrations(
    applied: dict, provenance: dict, migrations: list[dict]
) -> dict:
    """Record declared original-to-measured overlays even for equal originals."""
    combined = dict(applied)
    for identity in provenance.values():
        for target, record in identity.get("measured_harnesses", {}).items():
            original, measured = record["original_sha256"], record["measured_sha256"]
            if original == measured:
                continue
            matched = match_migration(migrations, target, original, measured)
            if matched is None or matched["reference"] != record["migration_reference"]:
                raise ValueError(
                    "measured Rust harness has no exact declared migration"
                )
            if target in combined and combined[target] != matched:
                raise ValueError(f"conflicting Rust workload migrations: {target}")
            combined[target] = matched
    return combined
