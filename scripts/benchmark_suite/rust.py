"""Discover and retain every Rust bench target, including specialized reports."""

from __future__ import annotations

import json
import math
import shutil
import tomllib
from pathlib import Path

from scripts.benchmark_suite.asof import asof_rows
from scripts.benchmark_suite.asof_e2e import asof_e2e_rows
from scripts.benchmark_suite.asof_eviction import asof_eviction_rows
from scripts.benchmark_suite.catalog import CONTRACT
from scripts.benchmark_suite.dependency_migrations import (
    applied_dependency_migrations,
    load_dependency_migrations,
    stamp_dependency_migrations,
)
from scripts.benchmark_suite.join_materialization import materialization_rows
from scripts.benchmark_suite.legacy import combine_blocks
from scripts.benchmark_suite.migrations import (
    BENCH_SOURCE,
    declared_migrations,
    load_migrations,
)
from scripts.benchmark_suite.normalize import criterion_rows, read_json
from scripts.benchmark_suite.process import ROOT, child_environment, command
from scripts.benchmark_suite.provenance import harness_sha256
from scripts.benchmark_suite.rust_harness import (
    COMMON_HARNESSES,
    common_harness,
    frozen_sql,
    with_harness_migrations,
    with_measured_harness,
)
from scripts.benchmark_suite.rust_provenance import (
    target_dependency_fingerprint,
    with_compiled_dependencies,
)
from scripts.benchmark_suite.sql_stream import sql_stream_rows
from scripts.benchmark_suite.window_groups import window_groups_rows
from scripts.toolkit import sha256_file, write_json
from scripts.verify_sql_datafusion_performance import verify_report
from scripts.write_criterion_provenance import build_provenance


def clear_stale_bench_binary(shared: Path, target: str) -> None:
    """Remove restored bench executables so each side links its own source.

    The shared target directory is cached across runs and hosts builds from
    both source trees. A restored executable whose unit hash collides with
    this side's can otherwise be re-selected as fresh, silently measuring the
    other revision's benchmark.
    """

    for stale in shared.glob(f"release/deps/{target}-*"):
        stale.unlink()


def bench_targets(source: Path) -> list[str]:
    manifest = tomllib.loads(
        (source / "crates/calc-flow/Cargo.toml").read_text(encoding="utf-8")
    )
    targets = [entry["name"] for entry in manifest["bench"]]
    if not targets or len(targets) != len(set(targets)):
        raise ValueError("invalid Rust benchmark inventory")
    return targets


def clear_stale_product_library(shared: Path) -> None:
    # Cargo unit hashes can collide across worktrees with different product code.
    for suffix in ("rlib", "rmeta"):
        for stale in shared.glob(f"release/deps/libcalc_flow-*.{suffix}"):
            stale.unlink()


def _bench_features(source: Path) -> dict[str, list[str]]:
    manifest_path = source / "crates/calc-flow/Cargo.toml"
    manifest = (
        tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    return {
        entry["name"]: entry.get("required-features", [])
        for entry in manifest.get("bench", [])
    }


def _bench_command(target: str, features: list[str]) -> list[str]:
    feature_args = ["--features", ",".join(features)] if features else []
    # Loop alignment was added to stabilize a since-retired sub-nanosecond
    # core getter benchmark. Removing it would shift every core timing, so
    # it stays until a measured change retires it. Align only the bench
    # target's loops; cargo rustc passes the extra codegen flag to that
    # target, not its deps.
    return (
        [
            "cargo",
            "rustc",
            "--locked",
            "--profile",
            "bench",
            "-p",
            "calc-flow",
            *feature_args,
            "--bench",
            target,
            "--message-format=json",
            "--",
            "-C",
            "llvm-args=--align-loops=64",
        ]
        if target == "core"
        else [
            "cargo",
            "bench",
            "--locked",
            "-p",
            "calc-flow",
            *feature_args,
            "--bench",
            target,
            "--no-run",
            "--message-format=json",
        ]
    )


async def build_binaries(
    source: Path, output: Path, shared: Path, *, targets: tuple[str, ...] | None = None
) -> dict:
    targets = targets if targets is not None else bench_targets(source)
    target_features = _bench_features(source)
    clear_stale_product_library(shared)
    environment = {
        **child_environment(),
        "CARGO_TARGET_DIR": str(shared),
        "CARGO_BUILD_JOBS": "2",
        "CARGO_INCREMENTAL": "0",
    }
    binaries = {}
    for target in targets:
        argv = _bench_command(target, target_features.get(target, []))
        log = output / f"build-{target}.jsonl"
        clear_stale_bench_binary(shared, target)
        with common_harness(source, output, target) as build_source:
            await command(
                argv,
                cwd=build_source,
                log=log,
                env=environment,
            )
        destination = output / target
        shutil.copy2(_compiled_executable(log, target), destination)
        binaries[target] = destination
    return binaries


def _compiled_executable(log: Path, target: str) -> str:
    artifacts = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        item = json.loads(line)
        if (
            item.get("reason") == "compiler-artifact"
            and item["target"]["name"] == target
            and item.get("executable")
        ):
            artifacts.append(item["executable"])
    if len(artifacts) != 1:
        raise ValueError(f"expected one compiled executable for {target}")
    return artifacts[0]


SQL_MINIMUM_SAMPLES = 20


def _require_baseline_samples(
    case_name: object, engine_name: str, samples: object
) -> list[float]:
    if not isinstance(samples, list):
        raise ValueError(f"baseline {case_name}/{engine_name} samples are incomplete")
    if len(samples) < SQL_MINIMUM_SAMPLES or any(
        isinstance(value, bool) or not isinstance(value, int | float) or value <= 0
        for value in samples
    ):
        raise ValueError(f"baseline {case_name}/{engine_name} samples are incomplete")
    return samples


def _baseline_report_rows(report: dict) -> dict:
    """Read one frozen baseline report under its own legacy field contract.

    The baseline evidence was verified under its contemporary contract when
    that revision was the candidate. Older field sets (for example before
    ``output_rows``) stay readable without weakening the candidate verifier;
    failed correctness or explicitly incomparable evidence is still rejected.
    """

    if not isinstance(report.get("cases"), list) or not report["cases"]:
        raise ValueError("baseline sql report has no cases")
    rows = {}
    for case in report["cases"]:
        correctness = case.get("correctness")
        if not isinstance(correctness, dict) or correctness.get("values") is not True:
            raise ValueError(f"baseline {case.get('name')} correctness failed")
        for field in ("schema", "rows", "keys", "order", "null_nan_mask", "values"):
            if field in correctness and correctness[field] is not True:
                raise ValueError(f"baseline {case.get('name')} correctness failed")
        comparability = case.get("comparability")
        if (
            isinstance(comparability, dict)
            and comparability.get("comparable") is not True
        ):
            raise ValueError(f"baseline {case.get('name')} is not comparable")
        for engine in ("calc_flow", "raw_datafusion"):
            samples = _require_baseline_samples(
                case.get("name"), engine, case.get(engine, {}).get("samples_ms")
            )
            rows[f"sql_datafusion_performance/{case['name']}/{engine}"] = {
                "samples": [value / 1000 for value in samples],
                "rows": case["rows"],
                "scope": "native-sql-paired-boundary",
                "metadata": {
                    "environment": report["environment"],
                    "correctness": case["correctness"],
                    "engine": case[engine],
                },
            }
    return rows


def sql_rows(path: Path, *, side: str) -> dict:
    report = read_json(path)
    if side == "baseline":
        return _baseline_report_rows(report)
    verify_report(report, minimum_samples=SQL_MINIMUM_SAMPLES, require_stable=False)
    return {
        f"sql_datafusion_performance/{case['name']}/{engine}": {
            "samples": [value / 1000 for value in case[engine]["samples_ms"]],
            "rows": case["rows"],
            "scope": "native-sql-paired-boundary",
            "metadata": {
                "environment": report["environment"],
                "correctness": case["correctness"],
                "engine": case[engine],
            },
        }
        for case in report["cases"]
        for engine in ("calc_flow", "raw_datafusion")
    }


def expression_chain_rows(path: Path) -> dict:
    report = read_json(path)
    cases = report["cases"]
    if (
        report["schema"] != "calc-flow.expression-chain.v1"
        or report["scope"] != "managed-ready-to-last-arrow"
        or report["tokio_workers"] != 1
        or report["check_only"] is not False
        or [case["batch_rows"] for case in cases] != [64, 4096]
    ):
        raise ValueError("invalid managed expression benchmark contract")
    return {
        f"stream_expression_chain/{case['batch_rows']}_rows_1t": _expression_chain_row(
            case, report["scope"]
        )
        for case in cases
    }


def _expression_chain_row(case: dict, scope: str) -> dict:
    samples = [observation["seconds"] for observation in case["samples"]]
    if (
        len(samples) != 20
        or not all(math.isfinite(seconds) and seconds > 0 for seconds in samples)
        or case["verified_ordered_arrow"] is not True
        or case["input_rows"] != 262_144
    ):
        raise ValueError("invalid managed expression observation")
    return {
        "samples": samples,
        "rows": case["input_rows"],
        "scope": scope,
        "metadata": {"oracle": case["oracle_sha256"], "recovery": case["recovery"]},
    }


async def run_binary(
    target: str, binary: Path, source: Path, output: Path, side: str
) -> dict:
    environment = {**child_environment(), "CRITERION_HOME": str(output / "criterion")}
    if target == "stream_expression_chain":
        path = output / "expression-chain.json"
        await command(
            [str(binary), "--samples", "20", "--output", str(path)],
            cwd=source,
            log=output / "run.log",
            env={**environment, "TOKIO_WORKER_THREADS": "1"},
        )
        return expression_chain_rows(path)
    if target == "stream_asof_eviction":
        path = output / "asof-eviction.json"
        await command(
            [str(binary), "--samples", "20", "--output", str(path)],
            cwd=source,
            log=output / "run.log",
            env=environment,
        )
        return asof_eviction_rows(path)
    if target == "stream_asof_perf":
        path = output / "asof.json"
        await command(
            [str(binary), "--output", str(path)],
            cwd=source,
            log=output / "run.log",
            env=environment,
        )
        return asof_rows(path)
    if target == "stream_window_groups":
        path = output / "window-groups.json"
        await command(
            [str(binary), "--samples", "20", "--output", str(path)],
            cwd=source,
            log=output / "run.log",
            env=environment,
        )
        return window_groups_rows(path)
    if target == "stream_sql_aggregate":
        path = output / "sql-stream.json"
        await command(
            [str(binary), "--samples", "20", "--output", str(path)],
            cwd=source,
            log=output / "run.log",
            env=environment,
        )
        return sql_stream_rows(path)
    if target == "stream_asof_e2e":
        path = output / "asof-e2e.json"
        await command(
            [str(binary), "--output", str(path)],
            cwd=source,
            log=output / "run.log",
            env=environment,
        )
        return asof_e2e_rows(path)
    if target == "stream_join_materialization":
        path = output / "materialization.json"
        await command(
            [str(binary), "--output", str(path)],
            cwd=source,
            log=output / "run.log",
            env=environment,
        )
        return materialization_rows(path)
    if target == "sql_datafusion_performance":
        path = output / "sql.json"
        await command(
            [
                str(binary),
                "--profile",
                "matched-adaptive",
                "--partitions",
                "4",
                "--samples",
                "20",
                "--warmups",
                "1",
                "--output",
                str(path),
            ],
            cwd=source,
            log=output / "run.log",
            env=environment,
        )
        return sql_rows(path, side=side)
    await command(
        [str(binary), "--bench"], cwd=source, log=output / "run.log", env=environment
    )
    return {
        f"{target}/{name}": row
        for name, row in criterion_rows(output / "criterion").items()
    }


async def allocation(binary: Path, source: Path, output: Path, side: str) -> dict:
    path = output / "allocation.json"
    role = "baseline" if side == "baseline" else "candidate"
    await command(
        [
            str(binary),
            "--warmup-dispatches",
            "1000",
            "--measured-dispatches",
            "10000",
            "--repetitions",
            "10",
            "--cases",
            "all-existing-data",
            "--role",
            role,
            "--output",
            str(path),
        ],
        cwd=source,
        log=output / "allocation.log",
        env=child_environment(),
    )
    report = read_json(path)
    if report["valid"] is not True or not report["cases"]:
        raise ValueError("allocation evidence is invalid or empty")
    return report


def _validate_allocation_report(side: str, report: dict) -> None:
    names = [case["name"] for case in report["cases"]]
    if report["role"] != side or report["valid"] is not True:
        raise ValueError("invalid allocation report or version role")
    if not names or len(names) != len(set(names)):
        raise ValueError("empty or duplicate allocation case inventory")


def _allocation_metric(name: str, metric: str, sides: dict) -> dict:
    values = {
        side: [rep["normalized"][metric] for rep in cases[name]["repetitions"]]
        for side, cases in sides.items()
    }
    return {
        "id": f"rust/allocation/{name}/{metric}",
        "family": "rust",
        "backend": "calc-flow",
        "scenario": name,
        "scope": "allocation-counter",
        "status": "ok",
        "kind": "metric",
        "metric": metric,
        "baseline_value": min(values["baseline"]),
        "candidate_value": min(values["candidate"]),
        "correctness": True,
    }


def _allocation_case_index(reports: dict) -> dict:
    for side, report in reports.items():
        _validate_allocation_report(side, report)
    sides = {
        side: {case["name"]: case for case in report["cases"]}
        for side, report in reports.items()
    }
    if set(sides["baseline"]) != set(sides["candidate"]):
        raise ValueError("allocation case sets differ")
    return sides


def allocation_rows(reports: dict) -> list[dict]:
    sides = _allocation_case_index(reports)
    rows = []
    for name, case in sides["candidate"].items():
        if not case["valid"] or not sides["baseline"][name]["valid"]:
            raise ValueError(f"invalid allocation case {name}")
        for metric in ("calls_per_dispatch", "bytes_per_dispatch"):
            rows.append(_allocation_metric(name, metric, sides))
    return rows


def _rust_provenance(roots: dict, output: Path) -> dict:
    identities = {}
    for side, source in roots.items():
        identity = with_measured_harness(
            build_provenance(
                source,
                [
                    Path(f"crates/calc-flow/benches/{name}.rs")
                    for name in bench_targets(source)
                ],
            ),
            output / side,
        )
        identities[side] = with_compiled_dependencies(
            identity,
            source,
            {
                name: output / side / f"build-{name}.jsonl"
                for name in bench_targets(source)
            },
            build_roots={
                target: Path(record["build_source"])
                for target, record in identity.get("measured_harnesses", {}).items()
            },
        )
    return identities


def _rust_build_files(
    side: str, source: Path, directory: Path, identity: dict
) -> list[str]:
    """Check each target's Cargo invocation and list its required artifacts."""
    features = _bench_features(source)
    overlays = identity.get("measured_harnesses", {})
    files = []
    for target in bench_targets(source):
        log = directory / f"build-{target}.jsonl"
        command_file = log.with_suffix(".command.json")
        record = read_json(command_file)
        if (
            record.get("exit_code") != 0
            or record.get("argv") != _bench_command(target, features[target])
            or record.get("cwd")
            != overlays.get(target, {}).get("build_source", str(source))
        ):
            raise ValueError(f"unexpected Rust build command for {side}/{target}")
        _compiled_executable(log, target)
        files.extend([target, log.name, command_file.name])
        if target in overlays:
            files.append(f"build-{target}.harness.json")
    return files


def _build_manifest(side: str, source: Path, directory: Path, identity: dict) -> dict:
    """Bind artifacts to the inputs and Cargo evidence the runner rechecks."""
    files = _rust_build_files(side, source, directory, identity)
    if {path.name for path in directory.iterdir()} - {"build.json"} != set(
        files
    ) or any((directory / name).is_symlink() for name in files):
        raise ValueError(f"incomplete or unexpected Rust artifacts for {side}")
    return {
        "side": side,
        "git_sha": identity["git_sha"],
        "harness_sha256": harness_sha256(),
        "workload_fingerprint": identity["workload_fingerprint"],
        "dependency_identity": identity["dependency_identity"],
        "compiled_dependency_fingerprint": identity["compiled_dependency_fingerprint"],
        "sha256": {name: sha256_file(directory / name) for name in files},
    }


async def build_rust_side(side: str, source: Path, output: Path) -> None:
    directory = output / side
    directory.mkdir(parents=True)
    await build_binaries(source, directory, ROOT / "target/benchmark-rust-build" / side)
    identity = _rust_provenance({side: source}, output)[side]
    write_json(
        directory / "build.json", _build_manifest(side, source, directory, identity)
    )


def load_rust_side(side: str, source: Path, directory: Path, identity: dict) -> dict:
    expected = _build_manifest(side, source, directory, identity)
    if read_json(directory / "build.json") != expected:
        raise ValueError(f"Rust build provenance or file hash mismatch for {side}")
    binaries = {name: directory / name for name in bench_targets(source)}
    # Artifact downloads discard execute bits. Restore only verified bench files.
    for binary in binaries.values():
        binary.chmod(0o700)
    return binaries


async def _rust_inputs(
    roots: dict, output: Path, *, prebuilt: bool
) -> tuple[dict, dict]:
    """Read Cargo evidence after local builds or before loading prebuilt binaries."""
    if not prebuilt:
        shared = ROOT / "target/benchmark-rust-build"
        binaries = {
            side: await build_binaries(source, output / side, shared)
            for side, source in roots.items()
        }
    provenance = _rust_provenance(roots, output)
    if prebuilt:
        binaries = {
            side: load_rust_side(side, source, output / side, provenance[side])
            for side, source in roots.items()
        }
    if set(binaries["baseline"]) - set(binaries["candidate"]):
        raise ValueError(
            "Rust benchmark targets removed; an explicit migration is required"
        )
    return binaries, provenance


async def measure_rust(
    shard: dict, releases: dict, roots: dict, output: Path, *, prebuilt: bool = False
) -> dict:
    binaries, provenance = await _rust_inputs(roots, output, prebuilt=prebuilt)
    blocks = {side: [] for side in roots}
    errors = []
    migrations = load_migrations(ROOT)
    applied = with_harness_migrations(
        declared_migrations(provenance, migrations), provenance, migrations
    )
    stamps = stamp_dependency_migrations(
        provenance,
        _stamp_fingerprints(provenance, applied),
        load_dependency_migrations(),
    )
    for index, side in enumerate(("baseline", "candidate", "candidate", "baseline")):
        block, failures = await _rust_block(
            binaries[side],
            roots[side],
            output / f"block-{index}-{side}",
            stamps[side],
            side,
        )
        errors.extend(f"{side}/{error}" for error in failures)
        blocks[side].append(block)
        (output / "blocks.json").write_text(
            json.dumps(blocks, indent=2) + "\n", encoding="utf-8"
        )
    cases = combine_blocks(shard, _without_retired_cases(blocks, applied))
    try:
        reports = await _allocation_reports(binaries, roots, output)
        cases.extend(allocation_rows(reports))
    except Exception as error:
        errors.append(f"allocation_regression: {error}")
    return {
        "contract": CONTRACT,
        "harness_sha256": harness_sha256(),
        "provenance": provenance,
        "binary_sha256": _binary_hashes(binaries),
        "shard": shard,
        "releases": releases,
        "cases": cases,
        "errors": errors,
        "expected_case_ids": [case["id"] for case in cases],
        "workload_migrations": sorted(
            applied.values(), key=lambda entry: entry["target"]
        ),
        "dependency_migrations": applied_dependency_migrations(stamps),
    }


def _target(name: str) -> str:
    return name.split("/", 1)[0]


def _names(side_blocks: list[dict]) -> set[str]:
    return {name for block in side_blocks for name in block}


def _measured_targets(side_blocks: list[dict]) -> set[str]:
    """Targets that report at least one case in every block of one side."""
    targets = [{_target(name) for name in block} for block in side_blocks]
    return set.intersection(*targets) if targets else set()


def _retired_cases(blocks: dict, applied: dict) -> set[str]:
    removed = _names(blocks["baseline"]) - _names(blocks["candidate"])
    eligible = _measured_targets(blocks["candidate"]) & applied.keys()
    return {name for name in removed if _target(name) in eligible}


def _without_retired_cases(blocks: dict, applied: dict) -> dict:
    """Drop cases a declared migration removed from the candidate bench source.

    A migrated target's candidate inventory is authoritative once the candidate
    measured that target: a case only its baseline blocks still report was
    removed deliberately. Without a declaration it stays a missing-block error.
    """
    retired = _retired_cases(blocks, applied)
    return {
        side: [
            {name: row for name, row in block.items() if name not in retired}
            for block in values
        ]
        for side, values in blocks.items()
    }


async def _allocation_reports(binaries: dict, roots: dict, output: Path) -> dict:
    return {
        side: await allocation(
            values["allocation_regression"], roots[side], output / side, side
        )
        for side, values in binaries.items()
    }


def _binary_hashes(binaries: dict) -> dict:
    return {
        side: {name: sha256_file(path) for name, path in values.items()}
        for side, values in binaries.items()
    }


def _with_fingerprints(measured: dict, fingerprints: dict) -> dict:
    return {
        name: {**row, "metadata": {**row["metadata"], **fingerprints}}
        for name, row in measured.items()
    }


def _migration_marker(declared: dict | None) -> dict:
    """Mark rows accepted through one declared migration with its reference."""
    return {} if declared is None else {"workload_migration": declared["reference"]}


def _stamp_fingerprints(provenance: dict, applied: dict) -> dict:
    """Per-side, per-target fingerprint metadata for row stamping.

    Each target's rows carry its own scoped workload fingerprint, so a changed
    bench source invalidates only that target; a declared migration re-baselines
    the stamp to the candidate identity and records its reference instead.
    """
    _require_common_harness(provenance)
    candidate_scoped = provenance["candidate"]["scoped_workload_fingerprints"]
    return {
        side: {
            target: {
                "machine_fingerprint": identity["machine_fingerprint"],
                "dependency_fingerprint": target_dependency_fingerprint(
                    identity, target
                ),
                "workload_fingerprint": identity.get(
                    "measured_workload_fingerprints", {}
                ).get(
                    target, candidate_scoped[target] if target in applied else scoped
                ),
                **_migration_marker(applied.get(target)),
            }
            for target, scoped in identity["scoped_workload_fingerprints"].items()
        }
        for side, identity in provenance.items()
    }


def _require_common_harness(provenance: dict) -> None:
    baseline_identity = provenance.get("baseline", {})
    candidate_identity = provenance["candidate"]
    baseline = baseline_identity.get("measured_harnesses", {})
    candidate = candidate_identity.get("measured_harnesses", {})
    baseline_targets = baseline_identity.get("scoped_workload_fingerprints", {})
    candidate_targets = candidate_identity["scoped_workload_fingerprints"]
    shared = (
        baseline_targets.keys() & candidate_targets.keys() & COMMON_HARNESSES.keys()
    )
    for target in baseline.keys() | candidate.keys() | shared:
        if _candidate_only_harness(target, baseline_identity, candidate_identity):
            continue
        if (
            target not in baseline
            or target not in candidate
            or any(
                baseline[target][key] != candidate[target][key]
                for key in ("measured_sha256", "harness_git_sha")
            )
        ):
            raise ValueError(
                f"Rust comparison requires a common measured harness: {target}"
            )


def _candidate_only_harness(target: str, baseline: dict, candidate: dict) -> bool:
    original = baseline.get("workload_identity", {}).get(
        BENCH_SOURCE.format(target=target)
    )
    return (
        (
            target not in baseline.get("scoped_workload_fingerprints", {})
            or frozen_sql(target, original)
        )
        and target in candidate["scoped_workload_fingerprints"]
        and target in candidate.get("measured_harnesses", {})
        and target not in baseline.get("measured_harnesses", {})
    )


async def _rust_block(
    binaries: dict, source: Path, output: Path, stamps: dict, side: str
) -> tuple[dict, list[str]]:
    block, errors = {}, []
    for target, binary in binaries.items():
        if target == "allocation_regression":
            continue
        try:
            measured = await run_binary(target, binary, source, output / target, side)
            block.update(_with_fingerprints(measured, stamps[target]))
        except Exception as error:
            errors.append(f"{target}: {error}")
    return block, errors
