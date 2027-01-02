"""Preserve existing fixture boundaries; compare whole-suite blocks honestly."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

from scripts.benchmark_suite.catalog import CONTRACT, LEGACY_SCALES
from scripts.benchmark_suite.dependency_migrations import dependency_migration_problem
from scripts.benchmark_suite.identity import (
    IDENTITIES,
    validate_component,
    validate_identity,
)
from scripts.benchmark_suite.normalize import pytest_rows, read_json
from scripts.benchmark_suite.process import ROOT, child_environment, command, install
from scripts.benchmark_suite.provenance import harness_sha256
from scripts.benchmark_suite.pytest_sources import (
    DATAFUSION_CASES,
    DATAFUSION_ORACLE_HASHES,
    ORACLE_CASES,
    ORACLE_HASHES,
    STREAM_OPERATOR_CASES,
    STREAM_ORACLE_HASHES,
    SYMBOLIC_SUPPORT_SHA256,
)
from scripts.benchmark_suite.report import comparison, validate_shards
from scripts.toolkit import FULL_SHA, git_output, sha256_file


def _change_message(field: str) -> str:
    return f"benchmark {field} changed; no timing classification"


_SOURCE_CHANGE = _change_message("benchmark_source_sha256")
_HELPER_CHANGES = {
    _change_message("benchmark_report_operator_oracles_sha256"): (
        STREAM_OPERATOR_CASES,
        STREAM_ORACLE_HASHES,
    ),
    _change_message("benchmark_datafusion_oracles_sha256"): (
        DATAFUSION_CASES,
        DATAFUSION_ORACLE_HASHES,
    ),
}
# Commit 83088c5d removed an obsolete profile label from an untimed plan assertion.
_ROLLING_EXPLAIN_SOURCES = {
    "baseline": "9abc1fc9a800ee545bc70c83b7c5550e0323f49eb34959b2d3f699a0d0b6fd4f",
    "candidate": "947f95f5b2093dd36a83a2f12cbcfeff76f56b72a992cabdcb57515dc847ed9a",
}
_ROLLING_EXPLAIN_CASES = frozenset(
    f"benchmarks/test_rolling_kernel.py::test_rolling_kernel_{indicator}[{scale}]"
    for indicator in ("sma20", "dual_sma")
    for scale in LEGACY_SCALES
)
_SYMBOLIC_BENCHMARK_SOURCE = "benchmarks/test_symbolic_baseline.py"
# This transition changes only the untimed query-count check for SCE08, but
# every benchmark in the file records its full source hash.
_SYMBOLIC_PROJECTION_SOURCES = {
    "baseline": "4c4b583bbc55a1593a9427f374f6adae380e8a95ad823ffb0885fe9af3eb7380",
    "candidate": "7001c9da8376288d8257862fbd35da0a0f2efdec17bcb3e84aaf2f2dfaba5935",
}


def _reviewed_oracle(name: str, blocks: dict, hashes: dict) -> dict:
    if not _matches_reviewed_blocks(name, blocks, hashes):
        return {}
    return {
        f"oracle_{key}_sha256": {"baseline": base, "candidate": head}
        for key, (base, head) in hashes.items()
    }


def _reviewed_pytest_source(family: str, name: str, blocks: dict) -> dict:
    if name in ORACLE_CASES.get(family, ()):
        hashes = ORACLE_HASHES[name.partition("::")[0]]
        transition = _reviewed_oracle(name, blocks, hashes)
        if transition:
            return transition
    if family == "python" and name in _ROLLING_EXPLAIN_CASES:
        label, sources = "rolling_explain_source_sha256", _ROLLING_EXPLAIN_SOURCES
    elif family in ("python", "lifecycle") and (
        name.partition("::")[0] == _SYMBOLIC_BENCHMARK_SOURCE
    ):
        label, sources = (
            "symbolic_projection_source_sha256",
            _SYMBOLIC_PROJECTION_SOURCES,
        )
    else:
        return {}
    hashes = {
        "source": (sources["baseline"], sources["candidate"]),
        "symbolic_support": (SYMBOLIC_SUPPORT_SHA256,) * 2,
    }
    if _matches_reviewed_blocks(name, blocks, hashes):
        return {label: sources.copy()}
    return {}


def _reviewed_hashes(hashes: dict, index: int) -> dict:
    return {f"benchmark_{key}_sha256": pair[index] for key, pair in hashes.items()}


def _matches_reviewed_blocks(name: str, blocks: dict, hashes: dict) -> bool:
    for index, side in enumerate(("baseline", "candidate")):
        expected = _reviewed_hashes(hashes, index)
        for block in blocks[side]:
            if not _matches_reviewed_source(block[name]["metadata"], expected):
                return False
    return True


def _matches_reviewed_source(metadata: dict, expected: dict) -> bool:
    try:
        validate_identity(metadata)
    except ValueError:
        return False
    support = metadata.get("benchmark_support_sha256")
    return (
        all(
            key in metadata and metadata[key] == value
            for key, value in expected.items()
        )
        and isinstance(support, str)
        and re.fullmatch(r"[0-9a-f]{64}", support) is not None
    )


def _pytest_source_hashes(source: Path, name: str) -> dict:
    path = name.partition("::")[0]
    benchmark = source / path
    hashes = {"benchmark_source_sha256": sha256_file(benchmark)}
    for module, (baseline, _) in ORACLE_HASHES.get(path, {}).items():
        if module == "source":
            continue
        helper = source / "benchmarks" / f"{module}.py"
        hashes[f"benchmark_{module}_sha256"] = (
            None if baseline is None and not helper.exists() else sha256_file(helper)
        )
    if name in _ROLLING_EXPLAIN_CASES:
        hashes["benchmark_symbolic_support_sha256"] = sha256_file(
            source / "benchmarks/symbolic_support.py"
        )
    return hashes


def pytest_arguments(family: str) -> list[str]:
    if family == "lifecycle":
        return [
            "benchmarks/test_symbolic_baseline.py::test_stream_window_checkpoint_and_recovery"
        ]
    return ["benchmarks", "-m", "not stream_lifecycle"]


async def _pytest_run(shard: dict, source: Path, site: Path, output: Path) -> dict:
    environment = {
        **child_environment(site),
        "PYTHONPATH": os.pathsep.join(str(path) for path in (site, source, ROOT)),
        "CALC_FLOW_BENCHMARK_SCALE": shard.get("scale", "standard"),
        "CALC_FLOW_SUITE_INVENTORY": str(output / "inventory.json"),
    }
    await command(
        [
            sys.executable,
            str(ROOT / "scripts/benchmark_suite/pytest_driver.py"),
            *pytest_arguments(shard["family"]),
            "-q",
            "--benchmark-only",
            "--benchmark-save-data",
            f"--benchmark-json={output / 'pytest.json'}",
        ],
        cwd=source,
        log=output / "run.log",
        env=environment,
    )
    rows = pytest_rows(output / "pytest.json")
    validate_shards(read_json(output / "inventory.json"), list(rows))
    rows = {
        name: {
            **row,
            "metadata": {
                **row["metadata"],
                "benchmark_support_sha256": sha256_file(ROOT / "benchmarks/support.py"),
                **_pytest_source_hashes(source, name),
            },
        }
        for name, row in rows.items()
    }
    if shard["family"] == "lifecycle":
        await command(
            [
                sys.executable,
                str(ROOT / "scripts/verify_stream_lifecycle_evidence.py"),
                str(output / "pytest.json"),
                "--minimum-rounds",
                "20",
            ],
            cwd=source,
            log=output / "verify.log",
            env=environment,
        )
    return rows


async def _setup(releases: dict, output: Path) -> dict:
    sites = {}
    for side in ("baseline", "candidate"):
        sites[side] = await install(releases[side], output / side)
    return sites


def _baseline_pytest_files(source: Path, revision: str) -> frozenset[str]:
    """Read the reviewed paths from the sealed commit, independent of collection."""
    if not FULL_SHA.fullmatch(revision):
        raise ValueError("expected a full baseline commit SHA")
    files = git_output(
        source, "ls-tree", "--name-only", f"{revision}^{{commit}}", "--", *ORACLE_HASHES
    )
    return frozenset(files.splitlines())


def _absent_pytest_files(
    blocks: dict, baseline_files: frozenset[str] | None
) -> frozenset[str]:
    """Two collections can omit the same node. Require independent source evidence."""
    if not baseline_files:
        return frozenset()
    absent = frozenset(ORACLE_HASHES) - baseline_files
    measured = {
        name.partition("::")[0] for block in blocks["baseline"] for name in block
    }
    if absent & measured:
        raise ValueError("baseline inventory contradicts the sealed source tree")
    if any(len(pair) != 2 or not all(pair) for pair in blocks.values()):
        return frozenset()
    return absent


def combine_blocks(
    shard: dict, blocks: dict, *, baseline_files: frozenset[str] | None = None
) -> list[dict]:
    absent = _absent_pytest_files(blocks, baseline_files)
    available = [block for values in blocks.values() for block in values]
    names = sorted({name for block in available for name in block})
    result = []
    for name in names:
        descriptor = _latest_descriptor(name, available)
        result.append(_block_row(shard, name, descriptor, blocks, absent))
    if not result:
        raise ValueError("legacy suite produced no cases")
    return result


def _latest_descriptor(name: str, available: list[dict]) -> dict:
    return next(block[name] for block in reversed(available) if name in block)


def _is_new_coverage(
    family: str, name: str, blocks: dict, absent: frozenset[str]
) -> bool:
    """A benchmark the candidate added has no baseline to pair against."""

    if any(name in block for block in blocks["baseline"]) or not all(
        name in block for block in blocks["candidate"]
    ):
        return False
    if name not in ORACLE_CASES.get(family, ()):
        return True
    path = name.partition("::")[0]
    return path in absent and _verified_pytest_addition(name, path, blocks)


def _verified_pytest_addition(name: str, path: str, blocks: dict) -> bool:
    rows = [block[name] for block in blocks["candidate"]]
    metadata = [row["metadata"] for row in rows]
    expected = _reviewed_hashes(ORACLE_HASHES[path], 1)
    return (
        _descriptor_problem(rows) is None
        and _fingerprint_problem(metadata) is None
        and all(_matches_reviewed_source(item, expected) for item in metadata)
    )


def _block_row(
    shard: dict,
    name: str,
    descriptor: dict,
    blocks: dict,
    absent: frozenset[str],
) -> dict:
    row = {
        "id": f"{shard['id']}/{name}",
        "family": shard["family"],
        "backend": "calc-flow",
        "scenario": name,
        "rows": descriptor["rows"],
        "scope": descriptor["scope"],
        "metadata": descriptor["metadata"],
    }
    if _is_new_coverage(shard["family"], name, blocks, absent):
        candidate = [block[name]["samples"] for block in blocks["candidate"]]
        return {
            **row,
            "status": "ok",
            "correctness": True,
            "comparison": "new",
            "baseline": [],
            "candidate": candidate,
            "result": comparison(
                {
                    **row,
                    "status": "ok",
                    "correctness": True,
                    "comparison": "new",
                    "baseline": [],
                    "candidate": candidate,
                }
            ),
        }
    problem = block_problem(name, blocks, rust=shard["family"] == "rust")
    if problem:
        transition = {}
        if problem == _SOURCE_CHANGE:
            transition = _reviewed_pytest_source(shard["family"], name, blocks)
        elif shard["family"] == "python" and problem in _HELPER_CHANGES:
            cases, hashes = _HELPER_CHANGES[problem]
            if name in cases:
                transition = _reviewed_oracle(name, blocks, hashes)
        if not transition:
            return {**row, "status": "error", "error": problem}
        row["metadata"] = {**row["metadata"], **transition}
    row = {
        **row,
        "status": "ok",
        "correctness": True,
        "comparison": "suite-blocks",
        **{
            side: [block[name]["samples"] for block in values]
            for side, values in blocks.items()
        },
    }
    return {**row, "result": comparison(row)}


def _missing_block(name: str, blocks: dict) -> bool:
    return any(
        len(values) != 2 or any(name not in block for block in values)
        for values in blocks.values()
    )


def block_problem(name: str, blocks: dict, *, rust: bool = False) -> str | None:
    if _missing_block(name, blocks):
        return "benchmark missing from a base/head confirmation block"
    rows = [block[name] for values in blocks.values() for block in values]
    problem = _descriptor_problem(rows)
    if problem:
        return problem
    return _fingerprint_problem(
        [row["metadata"] for row in rows],
        rust_blocks=(name, blocks) if rust else None,
    )


def _descriptor_problem(rows: list[dict]) -> str | None:
    for key in ("rows", "scope"):
        if any(row[key] != rows[0][key] for row in rows):
            return _change_message(key)
    return None


def _fingerprint_problem(
    metadata: list[dict], *, rust_blocks: tuple[str, dict] | None = None
) -> str | None:
    problem = _raw_identity_problem(metadata) or _required_fingerprints_problem(
        metadata
    )
    if problem:
        return problem
    if rust_blocks is not None:
        problem = dependency_migration_problem(*rust_blocks)
        if problem:
            return problem
    return _matching_fingerprints_problem(
        metadata, check_dependency=rust_blocks is None
    )


def _matching_fingerprints_problem(
    metadata: list[dict], *, check_dependency: bool
) -> str | None:
    for key in (
        "machine_fingerprint",
        "dependency_fingerprint",
        "workload_fingerprint",
        "benchmark_support_sha256",
    ):
        if key == "dependency_fingerprint" and not check_dependency:
            continue
        if any(row.get(key) != metadata[0].get(key) for row in metadata):
            return _change_message(key)
    source = metadata[0].get("benchmark_source_sha256")
    if any(row.get("benchmark_source_sha256") != source for row in metadata):
        return _SOURCE_CHANGE
    # A reviewed helper change must be the only differing helper.
    helpers = {
        key
        for row in metadata
        for key in row
        if key.startswith("benchmark_") and key.endswith("_sha256")
    } - {"benchmark_source_sha256", "benchmark_support_sha256"}
    changed = sorted(
        key
        for key in helpers
        if any(key not in row or row[key] != metadata[0].get(key) for row in metadata)
    )
    if changed:
        return _change_message(", ".join(changed))
    return None


def _required_fingerprints_problem(metadata: list[dict]) -> str | None:
    for name in IDENTITIES:
        key = f"{name}_fingerprint"
        if any(
            not isinstance(row.get(key), str)
            or re.fullmatch(r"[0-9a-f]{64}", row[key]) is None
            for row in metadata
        ):
            return f"benchmark {key} missing or malformed; no timing classification"
    return None


def _raw_identity_problem(metadata: list[dict]) -> str | None:
    keys = [f"{name}_identity" for name in IDENTITIES] + ["benchmark_support_sha256"]
    if not any(key in row for row in metadata for key in keys):
        return None
    try:
        for row in metadata:
            for name in IDENTITIES:
                validate_component(row, name)
    except ValueError as error:
        return str(error)
    return None


async def validate_sources(roots: dict, releases: dict) -> None:
    from scripts.profile_warm_stream import source_identity

    for side, root in roots.items():
        identity = await source_identity(root)
        if identity["git_clean"] is not True or any(
            identity[key] != releases[side][key]
            for key in ("git_sha", "source_sha256", "cargo_lock_sha256")
        ):
            raise ValueError(f"{side} source checkout differs from the sealed release")


async def observe_workers(
    sites: dict, releases: dict, roots: dict, output: Path
) -> dict:
    from scripts.benchmark_suite.measure import (
        _benchmark_packages,
        validate_environment,
        validate_package_versions,
    )
    from scripts.benchmark_suite.process import Worker

    observed = {}
    for side, site in sites.items():
        worker = await Worker.start(
            site, output / side / "identity", source=roots[side]
        )
        try:
            environment = await worker.request(operation="hello")
            validate_package_versions(environment, _benchmark_packages())
            observed[side] = validate_environment(environment, releases[side])
        finally:
            await worker.close()
    if observed["baseline"] != observed["candidate"]:
        raise ValueError("legacy worker environments differ")
    return observed["candidate"]


async def measure_legacy(
    shard: dict,
    releases: dict,
    output: Path,
    baseline: Path | None,
    *,
    prebuilt_rust: bool = False,
) -> dict:
    if baseline is None:
        raise ValueError("legacy comparison requires a baseline source checkout")
    roots = {"baseline": baseline.resolve(), "candidate": ROOT}
    await validate_sources(roots, releases)
    if shard["family"] == "rust":
        from scripts.benchmark_suite.rust import measure_rust

        return await measure_rust(
            shard, releases, roots, output, prebuilt=prebuilt_rust
        )
    sites = await _setup(releases, output)
    environment = await observe_workers(sites, releases, roots, output)
    blocks = {"baseline": [], "candidate": []}
    report = {
        "contract": CONTRACT,
        "harness_sha256": harness_sha256(),
        "environment": environment,
        "shard": shard,
        "releases": releases,
        "errors": [],
        "cases": [],
    }
    for index, side in enumerate(("baseline", "candidate", "candidate", "baseline")):
        destination = output / f"block-{index}-{side}"
        destination.mkdir(parents=True, exist_ok=True)
        try:
            block = await _pytest_run(shard, roots[side], sites[side], destination)
            blocks[side].append(block)
        except Exception as error:
            report["errors"].append(f"{side} block {index}: {error}")
            blocks[side].append({})
        (output / "blocks.json").write_text(
            json.dumps(blocks, indent=2) + "\n", encoding="utf-8"
        )
    try:
        baseline_files = await asyncio.to_thread(
            _baseline_pytest_files, roots["baseline"], releases["baseline"]["git_sha"]
        )
        report["cases"] = combine_blocks(shard, blocks, baseline_files=baseline_files)
    except ValueError as error:
        report["errors"].append(str(error))
    report["expected_case_ids"] = [case["id"] for case in report["cases"]]
    return report
