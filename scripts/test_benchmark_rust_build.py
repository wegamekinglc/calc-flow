from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.benchmark_suite import rust
from scripts.test_benchmark_rust_provenance import write_inputs


class RustBuildTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_complete_current_side_can_run_without_recompiling(self):
        with TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            output = root / "results"
            source = root / "crates/calc-flow"
            (source / "benches").mkdir(parents=True)
            (source / "benches/core.rs").write_text("fn main() {}")
            (source / "Cargo.toml").write_text('[[bench]]\nname = "core"\n')
            _, messages = write_inputs(root)

            async def compile_bench(argv, *, cwd, log, env):
                self.assertEqual(Path(env["CARGO_TARGET_DIR"]).name, "candidate")
                executable = root / "core-exe"
                executable.write_bytes(b"compiled core")
                messages[1]["executable"] = str(executable)
                log.write_text("\n".join(map(json.dumps, messages)))
                log.with_suffix(".command.json").write_text(
                    json.dumps({"argv": argv, "exit_code": 0, "cwd": str(cwd)})
                )

            with (
                patch.object(rust, "command", side_effect=compile_bench),
                patch(
                    "scripts.write_criterion_provenance._git_identity",
                    return_value="a" * 40,
                ),
                patch(
                    "scripts.write_criterion_provenance._rustc_version",
                    return_value="rustc",
                ),
                patch(
                    "scripts.write_criterion_provenance._cargo_version",
                    return_value="cargo",
                ),
            ):
                await rust.build_rust_side("candidate", root, output)
                identity = rust._rust_provenance({"candidate": root}, output)[
                    "candidate"
                ]
                directory = output / "candidate"
                binary = directory / "core"
                binary.chmod(0o644)
                self.assertEqual(
                    rust.load_rust_side("candidate", root, directory, identity),
                    {"core": binary},
                )
                self.assertTrue(binary.stat().st_mode & 0o100)
                for change in (
                    {"git_sha": "b" * 40},
                    {
                        "dependency_identity": {
                            **identity["dependency_identity"],
                            "rustc": "other",
                        }
                    },
                    {"compiled_dependency_fingerprint": "c" * 64},
                ):
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        rust.load_rust_side(
                            "candidate", root, directory, {**identity, **change}
                        )
                with self.assertRaises(ValueError):
                    rust.load_rust_side("baseline", root, directory, identity)
                with (
                    patch.object(rust, "harness_sha256", return_value="d" * 64),
                    self.assertRaises(ValueError),
                ):
                    rust.load_rust_side("candidate", root, directory, identity)
                for name in (
                    "build-core.jsonl",
                    "build-core.command.json",
                    "core",
                    "unexpected",
                ):
                    path = directory / name
                    original = path.read_bytes() if path.exists() else None
                    path.write_bytes(b"{}")
                    with self.subTest(name=name), self.assertRaises(ValueError):
                        rust.load_rust_side("candidate", root, directory, identity)
                    if original is None:
                        path.unlink()
                    else:
                        path.write_bytes(original)
                binary.unlink()
                with self.assertRaises(ValueError):
                    rust.load_rust_side("candidate", root, directory, identity)

    async def test_prebuilt_measurement_never_falls_back_to_local_builds(self):
        with TemporaryDirectory() as raw, patch.object(rust, "build_binaries") as build:
            root = Path(raw)
            with self.assertRaises((FileNotFoundError, ValueError)):
                await rust.measure_rust({}, {}, {"baseline": root}, root, prebuilt=True)
            build.assert_not_awaited()
