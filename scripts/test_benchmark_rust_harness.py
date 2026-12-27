from __future__ import annotations

import asyncio
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.benchmark_suite import rust_harness
from scripts.benchmark_suite.migrations import declared_migrations
from scripts.benchmark_suite.rust import _stamp_fingerprints, build_binaries
from scripts.benchmark_suite.rust_harness import (
    common_harness,
    with_measured_harness,
)
from scripts.benchmark_suite.rust_provenance import compiled_dependencies
from scripts.test_benchmark_rust_provenance import write_inputs
from scripts.toolkit import command_output, fingerprint_json

TARGET = "stream_join_perf"
BENCH = Path(f"crates/calc-flow/benches/{TARGET}.rs")
SQL = "sql_datafusion_performance"
SQL_BENCH = BENCH.with_name(f"{SQL}.rs")


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def checkout(
    root: Path, contents: bytes, lock: str = "product lock", *, sql: bytes | None = None
) -> str:
    path = root / BENCH
    path.parent.mkdir(parents=True)
    path.write_bytes(contents)
    if sql is not None:
        (root / SQL_BENCH).write_bytes(sql)
    (root / "Cargo.lock").write_text(lock, encoding="utf-8")
    for argv in (
        ["git", "init", "-q", str(root)],
        ["git", "add", "."],
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "Initial product",
        ],
    ):
        command_output(argv, cwd=root)
    return command_output(["git", "rev-parse", "HEAD"], cwd=root)


def registry(
    root: Path, baseline: bytes, candidate: bytes, *, target: str = TARGET
) -> None:
    path = root / "benchmarks/rust-workload-migrations.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "schema": "calc-flow.rust-workload-migrations.v1",
                "migrations": [
                    {
                        "target": target,
                        "baseline_sha256": digest(baseline),
                        "candidate_sha256": digest(candidate),
                        "reason": "Run the same benchmark on both products",
                        "reference": "benchmark followup",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


class CommonSqlHarnessTests(unittest.TestCase):
    def test_only_declared_pre_asof_sql_uses_the_frozen_baseline(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            baseline, candidate = root / "baseline", root / "candidate"
            checkout(baseline, b"join", sql=b"six cases")
            checkout(candidate, b"join", sql=b"seven cases")
            registry(candidate, b"six cases", b"seven cases", target=SQL)
            output = root / "output"
            frozen = digest(b"six cases")
            identity = {
                "scoped_workload_fingerprints": {SQL: "legacy"},
                "workload_identity": {SQL_BENCH.as_posix(): frozen},
                "machine_fingerprint": "machine",
            }
            current = {
                "scoped_workload_fingerprints": {SQL: "current"},
                "measured_harnesses": {
                    SQL: {"measured_sha256": digest(b"seven cases")}
                },
                "machine_fingerprint": "machine",
            }
            with (
                patch.object(rust_harness, "ROOT", candidate),
                patch.object(rust_harness, "PRE_ASOF_SQL", {frozen}),
                patch("scripts.benchmark_suite.rust.target_dependency_fingerprint"),
            ):
                with common_harness(baseline, output, SQL) as source:
                    self.assertEqual(source, baseline)
                self.assertEqual(with_measured_harness(identity, output), identity)
                pair = {"baseline": identity, "candidate": current}
                stamps = _stamp_fingerprints(
                    pair, {SQL: {"reference": "benchmark followup"}}
                )
                self.assertEqual(stamps["baseline"][SQL], stamps["candidate"][SQL])
                with (
                    patch.object(rust_harness, "load_migrations", return_value=[]),
                    self.assertRaisesRegex(ValueError, "declared.*migration"),
                    common_harness(baseline, output, SQL),
                ):
                    self.fail("frozen SQL entered a build without a migration")
                identity["workload_identity"][SQL_BENCH.as_posix()] = digest(b"unknown")
                with self.assertRaisesRegex(ValueError, "common.*harness"):
                    _stamp_fingerprints(pair, {})

    def test_sql_migrations_are_pinned_to_the_published_harnesses(self):
        before_projection = (
            "5f27dab38bb1aece7ed27d2ad219c0c1f2342fa410e25499d61de654299ab87f"
        )
        before_filter = (
            "7d3e187bc05e12774d136b3786e642581bb27369e80bd4c0f8f21fe8f4c09dba"
        )
        measured = digest((rust_harness.ROOT / SQL_BENCH).read_bytes())
        for source in (before_filter, before_projection, *rust_harness.PRE_ASOF_SQL):
            with self.subTest(source=source):
                migration = rust_harness._declaration(SQL, source, measured)
                self.assertIsNotNone(migration)
                self.assertEqual(migration["target"], SQL)

    def test_sql_and_join_use_independent_attestations_on_the_same_product(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            baseline, candidate = root / "baseline", root / "candidate"
            product = checkout(baseline, b"join", sql=b"old SQL")
            checkout(candidate, b"join", sql=b"new SQL")
            registry(candidate, b"old SQL", b"new SQL", target=SQL)
            output = root / "output"
            identity = {
                "git_sha": product,
                "scoped_workload_fingerprints": {TARGET: "join", SQL: "sql"},
                "workload_identity": {
                    BENCH.as_posix(): digest(b"join"),
                    SQL_BENCH.as_posix(): digest(b"old SQL"),
                },
            }
            with patch.object(rust_harness, "ROOT", candidate):
                for target in (TARGET, SQL):
                    with common_harness(baseline, output, target) as mirror:
                        expected = b"new SQL" if target == SQL else b"old SQL"
                        self.assertEqual((mirror / SQL_BENCH).read_bytes(), expected)
                        self.assertEqual(
                            (baseline / SQL_BENCH).read_bytes(), b"old SQL"
                        )
                measured = with_measured_harness(identity, output)
                records = measured["measured_harnesses"]
                self.assertEqual(set(records), {TARGET, SQL})
                self.assertEqual(records[SQL]["support_files"], {})
                self.assertEqual(records[SQL]["measured_sha256"], digest(b"new SQL"))
                self.assertEqual(records[SQL]["original_sha256"], digest(b"old SQL"))
                self.assertIsNone(records[TARGET]["migration_reference"])
                self.assertEqual(
                    rust_harness.revalidate_measured_harness(measured), measured
                )
                records[SQL]["measured_sha256"] = digest(b"old SQL")
                with self.assertRaisesRegex(ValueError, "attestation"):
                    rust_harness.revalidate_measured_harness(measured)


class CommonJoinHarnessTests(unittest.TestCase):
    def test_published_release_join_accepts_the_declared_common_harness(self):
        # Published 61a81f20 source; other byte pairs still require declarations.
        original = "2533de442d20cc252c0fbef406777d6d080ae901fb1a5e247078d807a771213b"
        measured = digest((rust_harness.ROOT / BENCH).read_bytes())
        declaration = rust_harness._declaration(TARGET, original, measured)
        self.assertIsNotNone(declaration)
        self.assertEqual(declaration["target"], TARGET)
        self.assertEqual(declaration["baseline_sha256"], original)
        self.assertEqual(declaration["candidate_sha256"], measured)

    def test_common_join_copies_and_attests_its_component_support(self):
        supports = {
            Path(
                "crates/calc-flow/benches/support/native_join_components.rs"
            ): b"component implementation",
            Path(
                "crates/calc-flow/benches/support/join_locator_expiration.rs"
            ): b"locator implementation",
        }
        with TemporaryDirectory() as raw:
            root = Path(raw)
            baseline, candidate = root / "baseline", root / "candidate"
            original = b"old harness"
            measured = b"mod native_join_components; mod join_locator_expiration;"
            product_sha = checkout(baseline, original)
            checkout(candidate, measured)
            for support, contents in supports.items():
                (candidate / support).parent.mkdir(parents=True, exist_ok=True)
                (candidate / support).write_bytes(contents)
            command_output(
                ["git", "add", *(str(path) for path in supports)], cwd=candidate
            )
            command_output(
                [
                    "git",
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.invalid",
                    "commit",
                    "-qm",
                    "Add component harness",
                ],
                cwd=candidate,
            )
            registry(candidate, original, measured)
            output = root / "output"
            with patch("scripts.benchmark_suite.rust_harness.ROOT", candidate):
                with common_harness(baseline, output, TARGET) as mirror:
                    for support, contents in supports.items():
                        self.assertEqual((mirror / support).read_bytes(), contents)
                        self.assertFalse((baseline / support).exists())
                identity = {
                    "git_sha": product_sha,
                    "workload_identity": {BENCH.as_posix(): digest(original)},
                    "scoped_workload_fingerprints": {TARGET: "original"},
                }
                record = with_measured_harness(identity, output)
                self.assertEqual(
                    record["measured_workload_fingerprints"][TARGET],
                    fingerprint_json(
                        {
                            BENCH.as_posix(): digest(measured),
                            **{
                                path.as_posix(): digest(contents)
                                for path, contents in supports.items()
                            },
                        }
                    ),
                )
                evidence = output / f"build-{TARGET}.harness.json"
                invalid = json.loads(evidence.read_text())
                locator = "crates/calc-flow/benches/support/join_locator_expiration.rs"
                invalid["support_files"][locator] = "0" * 64
                evidence.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, "attestation"):
                    with_measured_harness(identity, output)

    def test_same_old_harness_versions_keep_overlay_migration_markers(self):
        declaration = {
            "target": TARGET,
            "baseline_sha256": digest(b"old"),
            "candidate_sha256": digest(b"current"),
            "reason": "common checkpoint preparation lifecycle",
            "reference": "benchmark followup",
        }
        provenance = {
            side: {
                "machine_fingerprint": "machine",
                "workload_identity": {BENCH.as_posix(): digest(b"old")},
                "scoped_workload_fingerprints": {TARGET: "old"},
                "measured_workload_fingerprints": {TARGET: "common"},
                "measured_harnesses": {
                    TARGET: {
                        "original_sha256": digest(b"old"),
                        "measured_sha256": digest(b"current"),
                        "harness_git_sha": "b" * 40,
                        "migration_reference": "benchmark followup",
                    }
                },
            }
            for side in ("baseline", "candidate")
        }
        original = declared_migrations(provenance, [declaration])
        self.assertEqual(original, {})
        applied = rust_harness.with_harness_migrations(
            original, provenance, [declaration]
        )
        self.assertEqual(original, {})
        self.assertEqual(applied, {TARGET: declaration})
        with patch(
            "scripts.benchmark_suite.rust.target_dependency_fingerprint",
            return_value="compiled",
        ):
            stamps = _stamp_fingerprints(provenance, applied)
        for side in ("baseline", "candidate"):
            self.assertEqual(
                stamps[side][TARGET]["workload_migration"], "benchmark followup"
            )

    def test_overlay_migrations_keep_existing_declarations_and_fail_on_conflicts(self):
        declaration = {
            "target": TARGET,
            "baseline_sha256": digest(b"old"),
            "candidate_sha256": digest(b"current"),
            "reason": "common checkpoint preparation lifecycle",
            "reference": "benchmark followup",
        }
        provenance = {
            "baseline": {
                "measured_harnesses": {
                    TARGET: {
                        "original_sha256": digest(b"old"),
                        "measured_sha256": digest(b"current"),
                        "migration_reference": "benchmark followup",
                    }
                }
            }
        }
        existing = {"core": {"reference": "existing declaration"}}
        applied = rust_harness.with_harness_migrations(
            existing, provenance, [declaration]
        )
        self.assertEqual(applied, {**existing, TARGET: declaration})
        self.assertEqual(existing, {"core": {"reference": "existing declaration"}})
        with self.assertRaisesRegex(ValueError, "migration"):
            rust_harness.with_harness_migrations(existing, provenance, [])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            rust_harness.with_harness_migrations(
                {TARGET: {"reference": "other"}}, provenance, [declaration]
            )

    def test_both_products_compile_common_bytes_without_mutating_sources(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            baseline, candidate = root / "baseline", root / "candidate"
            old, current = b"old handler harness", b"prepared checkpoint harness"
            revisions = {
                "baseline": checkout(baseline, old),
                "candidate": checkout(candidate, current),
            }
            registry(candidate, old, current)
            for side, source in (("baseline", baseline), ("candidate", candidate)):
                original = (source / BENCH).read_bytes()
                output = root / "output" / side
                with patch("scripts.benchmark_suite.rust_harness.ROOT", candidate):
                    with common_harness(source, output, TARGET) as build_source:
                        self.assertNotEqual(build_source, source)
                        self.assertEqual((build_source / BENCH).read_bytes(), current)
                        self.assertEqual((source / BENCH).read_bytes(), original)
                        self.assertEqual(
                            (build_source / "Cargo.lock").read_text(), "product lock"
                        )
                    self.assertFalse(build_source.exists())
                self.assertEqual((source / BENCH).read_bytes(), original)
                identity = {
                    "git_sha": revisions[side],
                    "workload_identity": {BENCH.as_posix(): digest(original)},
                    "scoped_workload_fingerprints": {TARGET: "original"},
                }
                with patch("scripts.benchmark_suite.rust_harness.ROOT", candidate):
                    measured = with_measured_harness(identity, output)
                self.assertEqual(measured["git_sha"], revisions[side])
                self.assertEqual(
                    measured["workload_identity"], identity["workload_identity"]
                )
                evidence = measured["measured_harnesses"][TARGET]
                self.assertEqual(evidence["product_git_sha"], revisions[side])
                self.assertEqual(evidence["harness_git_sha"], revisions["candidate"])
                self.assertEqual(evidence["measured_sha256"], digest(current))
                self.assertEqual(
                    measured["measured_workload_fingerprints"][TARGET],
                    fingerprint_json({BENCH.as_posix(): digest(current)}),
                )

    def test_failed_or_cancelled_build_removes_owned_mirror(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            baseline, candidate = root / "baseline", root / "candidate"
            checkout(baseline, b"old")
            checkout(candidate, b"current")
            registry(candidate, b"old", b"current")
            for exception in (RuntimeError("build failed"), asyncio.CancelledError()):
                with self.subTest(exception=type(exception).__name__):
                    with (
                        patch("scripts.benchmark_suite.rust_harness.ROOT", candidate),
                        self.assertRaises(type(exception)),
                        common_harness(
                            baseline, root / "output", TARGET
                        ) as build_source,
                    ):
                        self.assertEqual(
                            (build_source / BENCH).read_bytes(), b"current"
                        )
                        self.assertEqual((baseline / BENCH).read_bytes(), b"old")
                        raise exception
                    self.assertFalse(build_source.exists())
                    self.assertEqual((baseline / BENCH).read_bytes(), b"old")

    def test_unknown_baseline_bytes_fail_before_overlay(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            baseline, candidate = root / "baseline", root / "candidate"
            checkout(baseline, b"unknown")
            checkout(candidate, b"current")
            registry(candidate, b"declared old", b"current")
            with (
                patch("scripts.benchmark_suite.rust_harness.ROOT", candidate),
                self.assertRaisesRegex(ValueError, "declared.*migration"),
                common_harness(baseline, root / "output", TARGET),
            ):
                self.fail("unknown workload entered a build")
            self.assertEqual((baseline / BENCH).read_bytes(), b"unknown")

    def test_dirty_product_checkout_is_rejected_without_modification(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            baseline, candidate = root / "baseline", root / "candidate"
            checkout(baseline, b"old")
            checkout(candidate, b"current")
            registry(candidate, b"old", b"current")
            (baseline / "Cargo.lock").write_text("edited lock", encoding="utf-8")
            with (
                patch("scripts.benchmark_suite.rust_harness.ROOT", candidate),
                self.assertRaisesRegex(ValueError, "clean tracked worktree"),
                common_harness(baseline, root / "output", TARGET),
            ):
                self.fail("dirty product entered a build")
            self.assertEqual((baseline / BENCH).read_bytes(), b"old")

    def test_missing_or_mismatched_harness_attestation_fails_closed(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            identity = {
                "git_sha": "a" * 40,
                "workload_identity": {BENCH.as_posix(): digest(b"old")},
                "scoped_workload_fingerprints": {TARGET: "original"},
            }
            with self.assertRaisesRegex(ValueError, "harness.*attestation"):
                with_measured_harness(identity, root)

    def test_attestation_revalidates_harness_revision_bytes_migration_and_owned_path(
        self,
    ):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            baseline, candidate = root / "baseline", root / "candidate"
            product_sha = checkout(baseline, b"old")
            checkout(candidate, b"current")
            registry(candidate, b"old", b"current")
            output = root / "output"
            with patch("scripts.benchmark_suite.rust_harness.ROOT", candidate):
                with common_harness(baseline, output, TARGET):
                    pass
                path = output / f"build-{TARGET}.harness.json"
                original = json.loads(path.read_text())
                identity = {
                    "git_sha": product_sha,
                    "workload_identity": {BENCH.as_posix(): digest(b"old")},
                    "scoped_workload_fingerprints": {TARGET: "original"},
                }
                invalid = [
                    {**original, "measured_sha256": "a" * 64},
                    {**original, "harness_git_sha": "b" * 40},
                    {**original, "migration_reference": "undeclared acceptance"},
                    {**original, "build_source": str(output / ".." / "foreign-source")},
                    [],
                ]
                for record in invalid:
                    with self.subTest(record=record):
                        path.write_text(json.dumps(record))
                        with self.assertRaises(ValueError):
                            with_measured_harness(identity, output)
                unknown = {**original, "original_sha256": "c" * 64}
                path.write_text(json.dumps(unknown))
                with self.assertRaisesRegex(ValueError, "declared.*migration"):
                    with_measured_harness(
                        {
                            **identity,
                            "workload_identity": {BENCH.as_posix(): "c" * 64},
                        },
                        output,
                    )

            document = {
                "schema": "calc-flow.common-rust-harness.v1",
                "target": TARGET,
                "path": BENCH.as_posix(),
                "product_git_sha": "b" * 40,
                "harness_git_sha": "c" * 40,
                "original_sha256": digest(b"old"),
                "measured_sha256": digest(b"current"),
                "migration_reference": "benchmark followup",
            }
            (root / f"build-{TARGET}.harness.json").write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "harness.*attestation"):
                with_measured_harness(identity, root)

    def test_owned_build_artifacts_preserve_original_locked_dependencies(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            log, messages = write_inputs(root)
            mirror = root / "owned-source"
            messages[1]["manifest_path"] = str(mirror / "crates/calc-flow/Cargo.toml")
            log.write_text("\n".join(json.dumps(row) for row in messages))
            result = compiled_dependencies(
                root, {"core": log}, build_roots={"core": mirror}
            )
            self.assertEqual(result["core"][0]["package"].get("checksum"), "a" * 64)
            self.assertTrue(
                any(
                    row["package"] == {"workspace_package": "crates/calc-flow"}
                    for row in result["core"]
                )
            )

    def test_pairing_uses_common_measured_harness_and_rejects_differing_bytes(self):
        provenance = {
            side: {
                "machine_fingerprint": "machine",
                "scoped_workload_fingerprints": {TARGET: side},
                "measured_workload_fingerprints": {TARGET: "common"},
                "measured_harnesses": {
                    TARGET: {"measured_sha256": "a" * 64, "harness_git_sha": "b" * 40}
                },
            }
            for side in ("baseline", "candidate")
        }
        with patch(
            "scripts.benchmark_suite.rust.target_dependency_fingerprint",
            return_value="compiled",
        ):
            stamps = _stamp_fingerprints(provenance, {})
            self.assertEqual(
                stamps["baseline"][TARGET]["workload_fingerprint"], "common"
            )
            self.assertEqual(stamps["baseline"][TARGET], stamps["candidate"][TARGET])
            provenance["baseline"]["measured_harnesses"][TARGET]["measured_sha256"] = (
                "c" * 64
            )
            with self.assertRaisesRegex(ValueError, "common.*harness"):
                _stamp_fingerprints(provenance, {})

    def test_candidate_only_join_is_new_coverage_but_shared_join_requires_attestation(
        self,
    ):
        provenance = {
            "baseline": {
                "machine_fingerprint": "machine",
                "scoped_workload_fingerprints": {"core": "same"},
            },
            "candidate": {
                "machine_fingerprint": "machine",
                "scoped_workload_fingerprints": {"core": "same", TARGET: "join"},
                "measured_workload_fingerprints": {TARGET: "common"},
                "measured_harnesses": {
                    TARGET: {
                        "measured_sha256": "a" * 64,
                        "harness_git_sha": "b" * 40,
                    }
                },
            },
        }
        with patch(
            "scripts.benchmark_suite.rust.target_dependency_fingerprint",
            return_value="compiled",
        ):
            stamps = _stamp_fingerprints(provenance, {})
            self.assertNotIn(TARGET, stamps["baseline"])
            self.assertEqual(
                stamps["candidate"][TARGET]["workload_fingerprint"], "common"
            )
            provenance["baseline"]["scoped_workload_fingerprints"][TARGET] = "join"
            with self.assertRaisesRegex(ValueError, "common.*harness"):
                _stamp_fingerprints(provenance, {})

    def test_shared_harness_missing_both_attestations_fails_closed(self):
        for target in (TARGET, SQL):
            with self.subTest(target=target):
                self._assert_missing_attestations_rejected(target)

    def _assert_missing_attestations_rejected(self, target):
        provenance = {
            side: {
                "machine_fingerprint": "machine",
                "scoped_workload_fingerprints": {target: "shared"},
            }
            for side in ("baseline", "candidate")
        }
        with (
            patch(
                "scripts.benchmark_suite.rust.target_dependency_fingerprint",
                return_value="compiled",
            ),
            self.assertRaisesRegex(ValueError, "common.*harness"),
        ):
            _stamp_fingerprints(provenance, {})


class CommonJoinBuildTests(unittest.IsolatedAsyncioTestCase):
    async def test_build_binaries_compiles_the_owned_common_harness(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            baseline, candidate = root / "baseline", root / "candidate"
            checkout(baseline, b"old")
            checkout(candidate, b"current")
            registry(candidate, b"old", b"current")
            output = root / "output"
            output.mkdir()

            async def command(_argv, **kwargs):
                source = kwargs["cwd"]
                self.assertNotEqual(source, baseline)
                self.assertEqual((baseline / BENCH).read_bytes(), b"old")
                self.assertEqual((source / BENCH).read_bytes(), b"current")
                executable = output / "compiled"
                executable.write_bytes(b"compiled original product with common harness")
                kwargs["log"].write_text(
                    json.dumps(
                        {
                            "reason": "compiler-artifact",
                            "target": {"name": TARGET},
                            "executable": str(executable),
                        }
                    )
                )

            with (
                patch("scripts.benchmark_suite.rust_harness.ROOT", candidate),
                patch("scripts.benchmark_suite.rust.command", side_effect=command),
            ):
                binaries = await build_binaries(
                    baseline, output, root / "cache", targets=(TARGET,)
                )
            self.assertEqual(
                binaries[TARGET].read_bytes(),
                b"compiled original product with common harness",
            )
            self.assertEqual((baseline / BENCH).read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
