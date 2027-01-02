from __future__ import annotations

import ast
import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _is_read_text_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "read_text"
    )


def _has_literal_utf8_encoding(node: ast.Call) -> bool:
    encoding = next(
        (keyword.value for keyword in node.keywords if keyword.arg == "encoding"),
        None,
    )
    return (
        isinstance(encoding, ast.Constant)
        and isinstance(encoding.value, str)
        and encoding.value.lower() == "utf-8"
    )


def _non_utf8_read_text_calls(tree: ast.AST) -> list[int]:
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if _is_read_text_call(node)
        and isinstance(node, ast.Call)
        and not _has_literal_utf8_encoding(node)
    )


class ReleaseConfigTests(unittest.TestCase):
    def test_current_python_surfaces_do_not_use_removed_compile_method(self) -> None:
        paths = [
            *sorted((ROOT / "benchmarks").glob("*.py")),
            *sorted((ROOT / "examples").glob("*.py")),
            ROOT / "README.md",
            ROOT / "examples/README.md",
            ROOT / "scripts/smoke_wheel.py",
            *(
                ROOT / path
                for path in (
                    "docs/api-reference.md",
                    "docs/getting-started.md",
                    "docs/introduction.md",
                    "docs/python-api.md",
                )
            ),
        ]
        for absolute_path in paths:
            path = absolute_path.relative_to(ROOT)
            with self.subTest(path=path):
                source = absolute_path.read_text(encoding="utf-8")
                self.assertNotIn(".compile()", source)
                self.assertNotIn(".compile(runtime)", source)
                self.assertNotIn('["pipeline"]', source)

    def test_generated_contracts_are_pinned_to_lf(self) -> None:
        attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
        for path in ("schemas/project-v3.schema.json",):
            with self.subTest(path=path):
                self.assertIn(f"{path} text eol=lf", attributes.splitlines())

    def test_kafka_ci_bounds_stale_apt_index_recovery(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        self.assertEqual(
            workflow.count("timeout 5m sudo apt-get"),
            3,
        )
        self.assertEqual(
            workflow.count("timeout 2m sudo apt-get"),
            3,
        )
        self.assertEqual(workflow.count("if ! install_libcurl_headers; then"), 3)

    def test_rustsec_waivers_are_consistent_and_scoped(self) -> None:
        advisory = "RUSTSEC-2026-0235"
        for path in (
            "AGENTS.md",
            ".github/workflows/ci-linux.yml",
            "scripts/verify_security_gates.py",
        ):
            with self.subTest(path=path):
                self.assertIn(
                    advisory,
                    (ROOT / path).read_text(encoding="utf-8"),
                )

        audit_path = Path("docs/verification.md")
        audit = (ROOT / audit_path).read_text(encoding="utf-8")
        self.assertIn(advisory, audit)
        self.assertIn("lockfile-only", audit.lower())
        self.assertIn("cargo tree --workspace --all-features -i rkyv", audit)

    def test_text_read_guard_rejects_non_utf8_encoding(self) -> None:
        tree = ast.parse('Path("fixture").read_text(encoding="latin-1")')
        self.assertEqual(_non_utf8_read_text_calls(tree), [1])

    def test_text_read_guard_sorts_multiple_violations(self) -> None:
        tree = ast.parse(
            'Path("first").read_text()\nPath("second").read_text(encoding="latin-1")'
        )
        tree.body.reverse()
        self.assertEqual(_non_utf8_read_text_calls(tree), [1, 2])

    def test_release_config_text_reads_pin_utf8(self) -> None:
        source = Path(__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        self.assertEqual(_non_utf8_read_text_calls(tree), [])

    def test_release_versions_are_calver_and_aligned(self) -> None:
        workspace = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
        version = workspace["workspace"]["package"]["version"]
        self.assertRegex(
            version,
            r"20\d{2}\.(?:[1-9]|1[0-2])\.(?:[1-9]|[12]\d|3[01])\Z",
        )
        exact_pin = f"={version}"
        binding = tomllib.loads(
            (ROOT / "crates/calc-flow-python/Cargo.toml").read_text(encoding="utf-8")
        )
        package = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

        self.assertEqual(binding["dependencies"]["calc-flow"]["version"], exact_pin)
        for name in ("calc-flow", "calc-flow-connectors", "calc-flow-python"):
            manifest = tomllib.loads(
                (ROOT / "crates" / name / "Cargo.toml").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["package"]["version"]["workspace"])
            for dependency in ("calc-flow", "calc-flow-connectors"):
                if dependency in manifest["dependencies"]:
                    self.assertEqual(
                        manifest["dependencies"][dependency]["version"], exact_pin
                    )
        lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
        for package_entry in lock["package"]:
            if package_entry["name"] in (
                "calc-flow",
                "calc-flow-connectors",
                "calc-flow-python",
            ):
                self.assertEqual(package_entry["version"], version)
        self.assertEqual(package["project"]["version"], version)
        self.assertEqual(package["project"]["name"], "calc-flow-python")
        self.assertEqual(package["tool"]["maturin"]["module-name"], "calc_flow._native")
        self.assertNotIn("features", package["tool"]["maturin"])
        self.assertIsInstance(binding["dependencies"]["pyo3"], str)
        self.assertIn(
            f'__version__ = "{version}"',
            (ROOT / "python/calc_flow/__init__.py").read_text(encoding="utf-8"),
        )

    def test_ci_uses_calver_bounds_and_release_uses_calver_tags(self) -> None:
        release_text = "\n".join(
            (ROOT / path).read_text(encoding="utf-8")
            for path in (
                ".github/workflows/ci-linux.yml",
                ".github/workflows/release.yml",
            )
        )
        self.assertNotIn(">=2.0.0a1", release_text)
        ci_workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn('">=5.0.0"', ci_workflow)
        self.assertNotIn('"<6"', ci_workflow)

        release_workflow = (ROOT / ".github/workflows/release.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn('- "calc-flow-python-v*"', release_workflow)
        self.assertNotIn('- "v5.*"', release_workflow)
        self.assertNotIn('- "v4.*"', release_workflow)
        self.assertIn("python scripts/verify_python_release.py", release_workflow)

    def test_python_projects_ship_license_files(self) -> None:
        for project in (ROOT,):
            with self.subTest(project=project):
                config = tomllib.loads(
                    (project / "pyproject.toml").read_text(encoding="utf-8")
                )
                self.assertEqual(config["project"]["license-files"], ["LICENSE"])
                license_text = (project / "LICENSE").read_text(encoding="utf-8")
                self.assertIn("Apache License", license_text)
                self.assertIn("Version 2.0, January 2004", license_text)

    def test_python_projects_publish_nonempty_readmes(self) -> None:
        for project in (ROOT,):
            with self.subTest(project=project):
                config = tomllib.loads(
                    (project / "pyproject.toml").read_text(encoding="utf-8")
                )
                readme = project / config["project"]["readme"]
                self.assertTrue(readme.read_text(encoding="utf-8").strip())

    def test_crate_excludes_integration_tests_and_ships_license(self) -> None:
        crate = ROOT / "crates/calc-flow"
        config = tomllib.loads((crate / "Cargo.toml").read_text(encoding="utf-8"))
        self.assertIn("tests/**", config["package"]["exclude"])
        license_text = (crate / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0, January 2004", license_text)

    def test_codacy_excludes_only_the_frozen_allocation_harness(self) -> None:
        config = (ROOT / ".codacy.yml").read_text(encoding="utf-8")
        harness_path = "crates/calc-flow/benches/allocation_regression.rs"
        frozen_harness = f'  - "{harness_path}"'

        self.assertEqual(config.count(frozen_harness), 1)
        self.assertNotIn('  - "crates/calc-flow/benches/**"', config)
        self.assertTrue((ROOT / harness_path).is_file())
        legacy_issue_slug = "_".join(("dal", "38"))
        self.assertFalse(
            (
                ROOT / f"crates/calc-flow/benches/{legacy_issue_slug}_allocation.rs"
            ).exists()
        )
        for path in (
            ".github/workflows/ci-linux.yml",
            "crates/calc-flow/Cargo.toml",
            harness_path,
        ):
            with self.subTest(path=path):
                self.assertNotRegex(
                    (ROOT / path).read_text(encoding="utf-8"),
                    r"(?i)dal(?:[_-]?38)",
                )

        harness = (ROOT / harness_path).read_text(encoding="utf-8")
        self.assertIn(
            'env::var("ALLOCATION_REGRESSION_BACKGROUND_LOAD_POLICY")',
            harness,
        )

    def test_release_maturin_actions_pin_tool_and_rust_versions(self) -> None:
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        action_count = workflow.count("uses: PyO3/maturin-action@")
        self.assertEqual(action_count, 5)
        self.assertEqual(workflow.count("maturin-version: v1.14.1"), action_count)
        self.assertEqual(workflow.count('rust-toolchain: "1.95.0"'), action_count)
        self.assertIn("--find-interpreter --features pyo3/abi3-py313", workflow)
        self.assertIn("--find-interpreter --features legacy-python", workflow)

    def test_pr_ci_checks_all_supported_python_versions(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        compatibility = workflow.split("  python-compatibility:\n", 1)[1].split(
            "  rust-core:\n", 1
        )[0]
        self.assertIn("  python-compatibility:\n", workflow)
        self.assertIn(
            "python-version: ['3.9', '3.10', '3.11', '3.12', '3.13', '3.14']",
            compatibility,
        )
        self.assertIn("  legacy-python-wheel:\n", workflow)
        self.assertIn("--features legacy-python", workflow)
        self.assertIn("      - legacy-python-wheel", compatibility)
        self.assertIn("      - package", compatibility)
        self.assertIn("actions/download-artifact@", compatibility)
        self.assertNotIn("maturin build", compatibility)

    def test_pr_ci_has_a_macos_core_smoke_job(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-macos.yml").read_text(encoding="utf-8")
        self.assertIn("  pull_request:\n", workflow)
        self.assertIn("runs-on: macos-latest", workflow)
        self.assertIn("cargo check -p calc-flow --lib", workflow)
        self.assertIn(
            "actions/checkout@df4cb1c069e1874edd31b4311f1884172cec0e10",
            workflow,
        )

    def test_pr_ci_core_wheel_uses_explicit_abi3_feature(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        package = workflow.split("  package:\n", 1)[1].split(
            "  legacy-python-wheel:\n", 1
        )[0]

        self.assertIn("uv build --sdist", package)
        self.assertIn(
            "uv build --wheel --config-setting 'build-args=--features pyo3/abi3-py313'",
            package,
        )
        self.assertNotIn("\n          uv build\n", package)

    def test_python_release_publishes_core_after_installed_wheel_tests(self) -> None:
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")

        self.assertIn("  prepare-python-release:\n", workflow)
        self.assertIn("python scripts/verify_python_release.py", workflow)
        self.assertIn("git fetch --no-tags origin main", workflow)
        self.assertIn('git cat-file -t "${GITHUB_REF}"', workflow)
        self.assertIn("  wheel-python-versions:\n", workflow)
        self.assertIn("  verify-core-artifacts:\n", workflow)
        self.assertIn("needs: [verify-core-artifacts, wheel-python-versions]", workflow)
        self.assertEqual(workflow.count("uses: pypa/gh-action-pypi-publish@"), 2)
        self.assertEqual(workflow.count("id-token: write"), 2)
        self.assertIn("name: pypi\n", workflow)
        self.assertIn("url: https://pypi.org/project/calc-flow-python/", workflow)
        self.assertIn("packages-dir: dist", workflow)
        self.assertNotIn("  studio-wheel:\n", workflow)
        self.assertIn(
            "if: github.event_name == 'push' && github.ref_type == 'tag'", workflow
        )
        self.assertNotIn("initial-baseline:", workflow)
        self.assertNotIn("skip-existing", workflow)

    def test_python_release_maps_six_interpreters_to_two_abi3_tiers(self) -> None:
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        test_matrix = workflow.split("  wheel-python-versions:\n", 1)[1].split(
            "    steps:\n", 1
        )[0]
        entries = re.findall(
            r'python_version: "([0-9.]+)"\n\s+base_tag: (cp[0-9]+)',
            test_matrix,
        )
        self.assertEqual(
            entries,
            [
                ("3.9", "cp39"),
                ("3.10", "cp39"),
                ("3.11", "cp39"),
                ("3.12", "cp39"),
                ("3.13", "cp313"),
                ("3.14", "cp313"),
            ],
        )
        self.assertIn(
            "dist/calc_flow_python-*-${{ matrix.base_tag }}-abi3-*.whl",
            workflow,
        )

    def test_python_release_guide_covers_rehearsal_and_trusted_publishers(self) -> None:
        guide = (ROOT / "docs/python-release.md").read_text(encoding="utf-8")

        for expected in (
            "`pypi`",
            "release.yml",
            "`calc-flow-python-v<version>`",
            "PyPI versions and files are immutable",
            "post-build unit tests",
        ):
            self.assertIn(expected, guide)

        procedure = guide.split("## Release procedure\n", 1)[1]
        bash_blocks = re.findall(
            r"^   ```bash\n(.*?)^   ```$", procedure, re.MULTILINE | re.DOTALL
        )
        # Bash removes escaped newlines and keeps ordinary command breaks.
        commands = [block.replace("\\\n", "").strip() for block in bash_blocks]
        tag_assignment = re.compile(
            r'release_tag="calc-flow-python-v\$\{release_version:\?[^"}\n]+\}"'
        )
        self.assertTrue(
            any(tag_assignment.fullmatch(command) for command in commands),
            "derive release_tag from release_version",
        )
        tag = 'git tag -a "$release_tag" -m "Release calc-flow-python $release_version"'
        self.assertIn(tag, commands, "default annotated tag command")
        portable_tag = re.compile(
            rf'{re.escape(tag)}[ \t]+-m "Publish-Python-v3: false"'
        )
        self.assertTrue(
            any(portable_tag.fullmatch(command) for command in commands),
            "portable-only opt-out on the same git tag command",
        )
        self.assertIn(
            'git push origin "$release_tag"', commands, "push the same release_tag"
        )

        release_table = guide.split("release\nrun:\n\n", 1)[1].split("\n\n", 1)[0]
        pipe_positions = {
            tuple(index for index, character in enumerate(line) if character == "|")
            for line in release_table.splitlines()
        }
        self.assertEqual(len(pipe_positions), 1)

    def test_public_package_tables_have_full_width_separators(self) -> None:
        for path in ("docs/api-reference.md", "docs/python-release.md"):
            source = (ROOT / path).read_text(encoding="utf-8")
            table = next(
                block for block in source.split("\n\n") if block.startswith("|")
            )
            rows = table.splitlines()
            with self.subTest(path=path):
                self.assertEqual(
                    len(
                        {
                            tuple(
                                index for index, char in enumerate(row) if char == "|"
                            )
                            for row in rows
                        }
                    ),
                    1,
                )
                self.assertTrue(
                    all(set(cell) == {"-"} for cell in rows[1].split("|")[1:-1])
                )

    def test_workflow_actions_are_sha_pinned(self) -> None:
        for name in (
            "benchmarks.yml",
            "benchmark-suite.yml",
            "ci-linux.yml",
            "ci-windows.yml",
            "release.yml",
        ):
            workflow = (ROOT / ".github" / "workflows" / name).read_text(
                encoding="utf-8"
            )
            for line in workflow.splitlines():
                step = line.strip()
                if not step.startswith("uses:") or "@" not in step:
                    continue
                action, _, reference = step.removeprefix("uses:").strip().partition("@")
                reference = reference.split()[0]
                with self.subTest(workflow=name, action=action):
                    self.assertEqual(len(reference), 40)
                    self.assertTrue(
                        all(character in "0123456789abcdef" for character in reference)
                    )

    def test_rust_test_dependencies_cover_runtime_model_imports(self) -> None:
        requirements = (
            (ROOT / "scripts/requirements-rust-tests.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        typing_dependency = next(
            dependency
            for dependency in project["project"]["dependencies"]
            if dependency.startswith("typing-extensions")
        )
        for dependency in ("numpy>=2.0.0", "pyarrow==24.0.0", typing_dependency):
            with self.subTest(dependency=dependency):
                self.assertIn(dependency, requirements)

    def test_rust_core_ci_sets_python_313_before_all_features(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        rust_core = workflow.split("  rust-core:\n", 1)[1].split(
            "  rust-coverage:\n", 1
        )[0]
        rust_test_command = (
            "python3.13 scripts/run_rust_tests.py --python-stress-runs 3"
        )

        setup_python = (
            "uses: actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1"
        )
        install_test_dependencies = (
            "python -m pip install -r scripts/requirements-rust-tests.txt"
        )
        self.assertIn(setup_python, rust_core)
        self.assertIn("python-version-file: .python-version", rust_core)
        self.assertIn(install_test_dependencies, rust_core)
        rust_core_header = rust_core.split("    steps:\n", 1)[0]
        self.assertNotIn("RUST_TEST_THREADS", rust_core_header)
        self.assertIn('CARGO_BUILD_JOBS: "3"', rust_core_header)
        self.assertIn('CARGO_PROFILE_DEV_DEBUG: "0"', rust_core_header)
        self.assertIn('CARGO_PROFILE_TEST_DEBUG: "0"', rust_core_header)
        self.assertLess(
            rust_core.index(setup_python),
            rust_core.index(
                "cargo clippy --workspace --lib --bins --tests --examples "
                "--all-features"
            ),
        )
        self.assertLess(
            rust_core.index(install_test_dependencies),
            rust_core.index(rust_test_command),
        )
        rust_test_step = rust_core.split("      - name: Run Rust tests\n", 1)[1].split(
            "      - name:", 1
        )[0]
        self.assertIn("timeout-minutes: 30", rust_test_step)
        self.assertIn(f"run: {rust_test_command}", rust_test_step)
        self.assertIn("      - name: Compile Rust tests\n", rust_core)
        compile_step = rust_core.split("      - name: Compile Rust tests\n", 1)[
            1
        ].split("      - name:", 1)[0]
        self.assertIn("timeout-minutes: 45", compile_step)
        self.assertIn(
            "run: python3.13 scripts/run_rust_tests.py --no-run", compile_step
        )
        self.assertLess(
            rust_core.index("      - name: Compile Rust tests\n"),
            rust_core.index("      - name: Run Rust tests\n"),
        )

    def test_coverage_bounds_build_resources_and_separates_compile_budget(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        coverage = workflow.split("  rust-coverage:\n", 1)[1].split(
            "  rust-supply-chain:\n", 1
        )[0]
        header = coverage.split("    steps:\n", 1)[0]
        self.assertIn('CARGO_BUILD_JOBS: "2"', header)
        self.assertIn('CARGO_PROFILE_DEV_DEBUG: "0"', header)
        self.assertIn('CARGO_PROFILE_TEST_DEBUG: "0"', header)
        reclaim_name = "      - name: Reclaim disk space for instrumented coverage\n"
        swap_name = "      - name: Add swap headroom for instrumented linking\n"
        compile_name = "      - name: Compile instrumented Rust targets\n"
        self.assertLess(coverage.index(reclaim_name), coverage.index(swap_name))
        self.assertLess(coverage.index(swap_name), coverage.index(compile_name))
        reclaim_step = coverage.split(reclaim_name, 1)[1].split("      - name:", 1)[0]
        for required in (
            "/usr/local/lib/android",
            "/usr/share/dotnet",
            'sudo rm -rf -- "$unused_sdk"',
            'df -h . "$RUNNER_TEMP"',
        ):
            self.assertIn(required, reclaim_step)
        swap_step = coverage.split(swap_name, 1)[1].split("      - name:", 1)[0]
        self.assertIn("sudo swapon", swap_step)
        compile_step = coverage.split(compile_name, 1)[1].split("      - name:", 1)[0]
        self.assertIn("timeout-minutes: 60", compile_step)
        self.assertIn("scripts/run_rust_coverage.py --no-run", compile_step)
        self.assertIn("free -m", compile_step)
        self.assertIn("--sort=-rss", compile_step)
        run_step = coverage.split(
            "      - name: Enforce combined Rust and connector line coverage\n", 1
        )[1].split("      - name:", 1)[0]
        self.assertIn("timeout-minutes: 30", run_step)
        self.assertIn("scripts/run_rust_coverage.py --no-clean", run_step)

    def test_rust_tests_and_coverage_run_in_parallel_jobs(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        rust_core = workflow.split("  rust-core:\n", 1)[1].split(
            "  rust-coverage:\n", 1
        )[0]
        rust_coverage = workflow.split("  rust-coverage:\n", 1)[1].split(
            "  rust-supply-chain:\n", 1
        )[0]

        rust_tests = "python3.13 scripts/run_rust_tests.py --python-stress-runs 3"
        coverage = "python3.13 scripts/run_rust_coverage.py"
        rustdoc = (
            'RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps'
        )

        self.assertIn(rust_tests, rust_core)
        self.assertIn(rustdoc, rust_core)
        self.assertNotIn(coverage, rust_core)
        self.assertNotIn("services:", rust_core)
        self.assertIn("services:", rust_coverage)
        self.assertIn(coverage, rust_coverage)
        self.assertNotIn(rust_tests, rust_coverage)
        self.assertNotIn("cargo clean", workflow)
        self.assertNotIn("FROZEN_ALLOCATION", workflow)
        self.assertNotIn("RUST_TEST_THREADS", workflow)

    def test_ci_uses_docs_only_classification_and_stable_gates(self) -> None:
        linux = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        windows = (ROOT / ".github/workflows/ci-windows.yml").read_text(
            encoding="utf-8"
        )

        for workflow, gate, next_job in (
            (linux, "linux-gate", "docs-check"),
            (windows, "windows-gate", "process-tree"),
        ):
            with self.subTest(gate=gate):
                changes = workflow.split("  changes:\n", 1)[1].split(
                    f"  {next_job}:\n", 1
                )[0]
                self.assertIn("  changes:\n", workflow)
                self.assertIn("scripts/classify_ci_changes.py", workflow)
                self.assertIn(
                    "docs_only: ${{ steps.classify.outputs.docs_only }}", workflow
                )
                self.assertIn("uses: actions/setup-python@", changes)
                self.assertIn("python-version-file: .python-version", changes)
                self.assertIn("cancel-in-progress: true", workflow)
                self.assertIn(f"  {gate}:\n", workflow)
                self.assertIn("if: always()", workflow.split(f"  {gate}:\n", 1)[1])

        self.assertIn("  docs-check:\n", linux)
        self.assertIn('run: git diff --check "$BASE_SHA" "$HEAD_SHA"', linux)
        docs_check = linux.split("  docs-check:\n", 1)[1].split(
            "  coverage-baseline:\n", 1
        )[0]
        self.assertNotIn("if: needs.changes.outputs.docs_only", docs_check)

        linux_gate = linux.split("  linux-gate:\n", 1)[1]
        docs_result_check = 'test "$DOCS_RESULT" = success'
        self.assertIn(docs_result_check, linux_gate)
        self.assertLess(
            linux_gate.index(docs_result_check),
            linux_gate.index('if [ "$DOCS_ONLY" = true ]; then'),
        )

    def test_linux_ci_builds_the_core_wheel_once_for_consumers(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        package = workflow.split("  package:\n", 1)[1].split(
            "  legacy-python-wheel:\n", 1
        )[0]

        self.assertIn("needs: changes", package)
        self.assertNotIn("needs: lint-and-test", package)
        self.assertIn("name: python-distributions", package)
        self.assertEqual(workflow.count("name: Download core distributions"), 1)

    def test_ci_runs_repository_contracts_and_python_examples(self) -> None:
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        dev = pyproject.split("dev = [\n", 1)[1].split("]\n", 1)[0]
        self.assertIn('"pytest-benchmark>=5.2"', dev)

        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        lint = workflow.split("  lint-and-test:\n", 1)[1].split("  package:\n", 1)[0]
        marker = "      - name: Test repository contracts and examples\n"
        examples = lint.split(marker, 1)[1].split("      - name:", 1)[0]

        for path in (
            "tests/test_benchmark_support.py",
            "tests/test_v1_contract_fixtures.py",
        ):
            self.assertIn(path, examples)
        self.assertIn("pytest -q", examples)
        self.assertIn("JAX_PLATFORMS=cpu", examples)
        self.assertIn("scripts/run_examples.py --surface python", examples)
        self.assertLess(
            lint.index("uv pip install"), lint.index("scripts/run_examples.py")
        )

    def test_ci_executes_script_unit_tests(self) -> None:
        windows_test = (
            "scripts.test_run_rust_tests.RustTestHarnessTests."
            "test_timeout_cleans_up_the_test_binary_process_tree_on_windows"
        )

        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        self.assertIn("python -m unittest \\", workflow)
        self.assertIn("scripts.test_run_rust_tests", workflow)
        self.assertIn("scripts.test_verify_python_release", workflow)

        windows_ci = (ROOT / ".github/workflows/ci-windows.yml").read_text(
            encoding="utf-8"
        )
        runner_tests = (ROOT / "scripts/test_run_rust_tests.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("name: Windows CI", windows_ci)
        self.assertIn("WINDOWS_PROCESS_TREE_EVIDENCE", runner_tests)
        windows_job = windows_ci.split("  process-tree:\n", 1)[1].split(
            "  rust-tests:\n", 1
        )[0]
        self.assertIn("runs-on: windows-latest", windows_job)
        self.assertIn("timeout-minutes: 10", windows_job)
        self.assertIn("WINDOWS_RUNNER_EVIDENCE", windows_job)
        self.assertIn(windows_test, windows_job)

        rust_job = windows_ci.split("  rust-tests:\n", 1)[1].split(
            "  python-tests:\n", 1
        )[0]
        self.assertIn("runs-on: windows-latest", rust_job)
        self.assertIn('CARGO_PROFILE_DEV_DEBUG: "0"', rust_job)
        self.assertIn("python scripts/run_rust_tests.py", rust_job)
        # The harness serializes the embedded-Python lib test itself, so the
        # core crate must not run with RUST_TEST_THREADS forced to one.
        self.assertNotIn("RUST_TEST_THREADS", rust_job)

        python_job = windows_ci.split("  python-tests:\n", 1)[1].split(
            "  clippy:\n", 1
        )[0]
        self.assertIn("runs-on: windows-latest", python_job)
        self.assertIn("    timeout-minutes: 60\n", python_job)
        self.assertIn('CARGO_PROFILE_DEV_DEBUG: "0"', python_job)
        self.assertIn("uv run pytest", python_job)

    def test_windows_full_pytest_uses_workspace_release_profile(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-windows.yml").read_text(
            encoding="utf-8"
        )
        job = workflow.split("  python-tests:\n", 1)[1].split("  clippy:\n", 1)[0]
        self.assertIn("run: uv sync --extra dev", job)
        self.assertIn(
            "uv run pytest -q -n auto --dist load -p no:benchmark python/tests",
            " ".join(job.split()),
        )
        self.assertNotIn("CARGO_PROFILE_RELEASE_", workflow.split("jobs:", 1)[0] + job)
        self.assertNotIn("--profile", job)
        self.assertIn("MATURIN_PEP517_ARGS: --locked --timings", job)

    def test_sum_tool_tests_run_after_installing_dev_dependencies(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        lint = workflow.split("  lint-and-test:\n", 1)[1].split("  package:\n", 1)[0]
        package = workflow.split("  package:\n", 1)[1].split(
            "  legacy-python-wheel:\n", 1
        )[0]
        command = "uv run --no-sync python -m unittest"

        self.assertIn(command, lint)
        self.assertLess(lint.index("uv sync --extra dev"), lint.index(command))
        for module in (
            "scripts.test_sum_state",
            "scripts.test_sum_state_build",
            "scripts.test_sum_state_profile",
            "scripts.test_sum_followup",
            "scripts.test_sum_batch_parallel",
            "scripts.test_sum_inline_state",
            "scripts.test_sum_columnar_keys",
            "scripts.test_sum_candidate_ranks",
            "scripts.test_sum_case_projection",
        ):
            self.assertIn(module, lint)
            self.assertNotIn(module, package)

    def test_agents_rust_runner_uses_synced_python_dependencies(self) -> None:
        agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        sync = "uv sync --extra dev"
        runner = "uv run python scripts/run_rust_tests.py"

        self.assertIn("NumPy and PyArrow", agents)
        self.assertIn(runner, agents)
        self.assertLess(agents.index(sync), agents.index(runner))

    def _legacy_scale_names(self) -> tuple[str, ...]:
        support = ast.parse(
            (ROOT / "benchmarks/support.py").read_text(encoding="utf-8")
        )
        scales = next(
            node.value
            for node in support.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "SCALES"
                for target in node.targets
            )
        )
        return tuple(ast.literal_eval(key) for key in scales.keys)

    def test_scheduled_suite_catalog_matches_legacy_scales(self) -> None:
        from scripts.benchmark_suite.catalog import LEGACY_SCALES, ROW_SCALES, shards

        names = self._legacy_scale_names()
        self.assertEqual(names, LEGACY_SCALES)
        self.assertIn("nightly", LEGACY_SCALES)
        self.assertEqual(ROW_SCALES, tuple(10**n for n in range(1, 8)))
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("scripts.benchmark_suite catalog", workflow)
        self.assertEqual(
            {s["scale"] for s in shards() if s["family"] == "python"},
            set(names),
        )

    def test_linux_ci_reports_parallel_coverage_to_coveralls(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")

        self.assertEqual(workflow.count("uses: coverallsapp/github-action@"), 3)
        self.assertEqual(workflow.count("parallel: true"), 2)
        self.assertEqual(workflow.count("format: cobertura"), 1)
        for flag, report in (
            ("python", "file: coverage.xml"),
            ("rust", "file: rust-lcov.info"),
        ):
            with self.subTest(flag=flag):
                self.assertIn(f"flag-name: {flag}", workflow)
                self.assertIn(report, workflow)

        finish, gate = workflow.split("  coveralls-finish:\n", 1)[1].split(
            "  linux-gate:\n", 1
        )
        self.assertIn("- lint-and-test", finish)
        self.assertIn("- rust-coverage", finish)
        condition = finish.split("    if: ", 1)[1].split("    runs-on:", 1)[0]
        self.assertEqual(
            " ".join(condition.removeprefix(">-").split()),
            "always() && needs.changes.outputs.docs_only != 'true' && "
            "needs.lint-and-test.result == 'success' && "
            "needs.rust-coverage.result == 'success'",
        )
        self.assertIn("parallel-finished: true", finish)
        for result in ("LINT_RESULT", "RUST_COVERAGE_RESULT", "COVERALLS_RESULT"):
            self.assertIn(f'"${result}"', gate)

    def test_coverage_comparison_uses_one_verified_base_without_relabeling(
        self,
    ) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        self.assertIn("  coverage-baseline:\n", workflow)
        baseline = workflow.split("  coverage-baseline:\n", 1)[1].split(
            "  connector-containers:\n", 1
        )[0]
        self.assertIn("scripts/resolve_coverage_baseline.py", baseline)
        self.assertIn("statuses: read", baseline)
        self.assertIn(
            "github.event.pull_request.base.sha || github.event.before", baseline
        )
        self.assertIn("if: needs.changes.outputs.docs_only != 'true'", baseline)
        self.assertNotIn("continue-on-error", baseline)
        self.assertIn("coverage-baseline.json", baseline)
        for job in ("lint-and-test", "rust-coverage"):
            section = re.split(
                r"\n  (?=\S)", workflow.split(f"  {job}:\n", 1)[1], maxsplit=1
            )[0]
            self.assertIn("- coverage-baseline", section)
            self.assertIn(
                "compare-sha: ${{ needs.coverage-baseline.outputs.compare_sha }}",
                section,
            )
            self.assertNotIn("git-commit:", section)
            self.assertNotIn("carryforward:", section)
        gate = workflow.split("  linux-gate:\n", 1)[1]
        self.assertIn("- coverage-baseline", gate)
        self.assertIn('"$COVERAGE_BASELINE_RESULT"', gate)

    def test_coveralls_download_policy_is_scoped_to_all_three_reports(self) -> None:
        workflow = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        policy = "CURL_HOME: ${{ github.workspace }}/.github/coveralls"
        self.assertEqual(workflow.count(policy), 3)
        for job in ("lint-and-test", "rust-coverage", "coveralls-finish"):
            with self.subTest(job=job):
                section = re.split(
                    r"\n  (?=\S)", workflow.split(f"  {job}:\n", 1)[1], maxsplit=1
                )[0]
                self.assertIn(policy, section)
                self.assertIn("timeout-minutes: 10", section)
                self.assertIn(
                    "uses: coverallsapp/github-action@"
                    "8d6379e14d29928660c4ba802d8e85393440b329",
                    section,
                )
                self.assertNotIn("fail-on-error: false", section)
                self.assertNotIn("continue-on-error:", section)
                self.assertLess(
                    section.index("uses: actions/checkout@"), section.index(policy)
                )
        self.assertIn("scripts.test_coveralls_download", workflow)

    def test_performance_workflows_cover_p1_and_p2_evidence(self) -> None:
        from scripts.benchmark_suite.catalog import shards
        from scripts.benchmark_suite.legacy import pytest_arguments
        from scripts.benchmark_suite.rust import bench_targets

        families = {shard["family"] for shard in shards()}
        self.assertTrue({"rust", "lifecycle"} <= families)
        self.assertEqual(
            set(bench_targets(ROOT)),
            {
                "core",
                "native_array",
                "stream_union",
                "m4_state_window",
                "stream_join_perf",
                "stream_asof_perf",
                "stream_asof_e2e",
                "stream_asof_eviction",
                "stream_expression_chain",
                "stream_sql_aggregate",
                "stream_window_groups",
                "stream_join_materialization",
                "allocation_regression",
                "sql_datafusion_performance",
            },
        )

        self.assertEqual(
            pytest_arguments("lifecycle"),
            [
                "benchmarks/test_symbolic_baseline.py::test_stream_window_checkpoint_and_recovery"
            ],
        )
        self.assertIn("not stream_lifecycle", pytest_arguments("python"))
        core = (ROOT / "crates/calc-flow/benches/core.rs").read_text(encoding="utf-8")
        for case in (
            "stream/channel_fanin_2",
            "stream/channel_fanin_4",
            "stream/channel_fanin_8",
            "stream/backpressure_saturated",
        ):
            self.assertIn(case, core)

    def test_benchmark_suite_isolates_stream_lifecycle_evidence(self) -> None:
        from scripts.benchmark_suite.catalog import shards
        from scripts.benchmark_suite.legacy import pytest_arguments

        self.assertIn("not stream_lifecycle", pytest_arguments("python"))
        self.assertIn({"id": "lifecycle", "family": "lifecycle"}, shards())
        legacy = (ROOT / "scripts/benchmark_suite/legacy.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("scripts/verify_stream_lifecycle_evidence.py", legacy)

        from scripts.release_performance import LIFECYCLE, TARGETS

        self.assertIn("stream_join_perf", TARGETS)
        self.assertEqual(
            LIFECYCLE,
            "benchmarks/test_symbolic_baseline.py::test_stream_window_checkpoint_and_recovery",
        )

    def test_python_package_selects_installable_pyarrow_and_numpy(self) -> None:
        core = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = core["project"]
        requirements = (
            "pyarrow>=12.0.1,<22; python_version < '3.10'",
            "pyarrow>=12.0.1,<25; python_version >= '3.10' and python_version < '3.12'",
            "pyarrow>=24.0.0,<25; python_version >= '3.12'",
            "pyarrow-hotfix>=0.7,<1; python_version < '3.12'",
        )
        for requirement in requirements:
            with self.subTest(requirement=requirement):
                self.assertIn(requirement, project["dependencies"])
        self.assertFalse(any(r.startswith("numpy") for r in project["dependencies"]))
        for extra in ("numpy", "array", "benchmark", "dev"):
            with self.subTest(extra=extra):
                self.assertEqual(
                    [
                        r
                        for r in project["optional-dependencies"][extra]
                        if r.startswith("numpy")
                    ],
                    [
                        "numpy>=1.26.4; python_version < '3.12'",
                        "numpy>=2.0.0; python_version >= '3.12'",
                    ],
                )

    def test_final_release_error_docs_do_not_claim_alpha_status(self) -> None:
        stale_claims = {
            "crates/calc-flow/src/error.rs": (
                "Public v2-alpha error surface",
                "while the Rust API is alpha",
            ),
            "crates/calc-flow-python/src/error.rs": ("non-exhaustive during alpha",),
        }

        for path, claims in stale_claims.items():
            text = (ROOT / path).read_text(encoding="utf-8")
            with self.subTest(path=path):
                for claim in claims:
                    self.assertNotIn(claim, text)

    def test_normative_docs_use_final_package_and_project_versions(self) -> None:
        workspace = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
        package = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        version = workspace["workspace"]["package"]["version"]
        self.assertEqual(package["project"]["version"], version)

        documentation = {
            "README.md": ("# Calc Flow\n", "uv add calc-flow-python"),
            "docs/api-reference.md": (
                "# Calc Flow API reference\n",
                f"`calc-flow-python=={version}`",
                f'`calc-flow = "{version}"`',
                "Project format version `3`",
                "Published package versions can lag",
                "getting-started.md#build-and-install-from-source",
            ),
            "docs/getting-started.md": (
                "uv add calc-flow-python",
                "## Build and install from source",
                "For a build from this checkout, confirm that Calc Flow reports "
                f"version `{version}`.",
                "A published installation reports the release selected by the "
                "package manager,",
            ),
            "docs/python-api.md": (
                "`calc-flow-python`",
                f"version `{version}` in the current checkout",
                "uv add calc-flow-python",
                "uv run maturin develop",
                "use a source build when the published package has a "
                "different version.",
            ),
            "docs/rust-api.md": (
                "`calc-flow` crate",
                "Work from the repository root for the current native runtime",
                "cargo test -p calc-flow --all-targets",
                "cargo doc -p calc-flow --no-deps",
            ),
        }
        stale_package_claims = tuple(
            claim
            for stale_version in ("2.0", "4.0", "5.0")
            for claim in (
                f"Calc Flow {stale_version}",
                f'calc-flow = "{stale_version}.0"',
                f"calc-flow=={stale_version}.0",
                f"calc-flow@{stale_version}.0",
                f"calc-flow-python=={stale_version}.0",
                f"version `{stale_version}.0`",
            )
        )

        for path, required in documentation.items():
            text = (ROOT / path).read_text(encoding="utf-8")
            with self.subTest(path=path):
                for claim in required:
                    self.assertIn(claim, text)
                for claim in stale_package_claims:
                    self.assertNotIn(claim, text)

    def test_batch_metadata_docs_match_runtime_contract(self) -> None:
        introduction = (ROOT / "docs/introduction.md").read_text(encoding="utf-8")
        self.assertIn(
            "metadata contains a source identifier, non-negative sequence, and\n"
            "  JSON-compatible attributes.",
            introduction,
        )

        rust_api = (ROOT / "docs/rust-api.md").read_text(encoding="utf-8")
        self.assertIn(
            "`BatchMetadata::new(source, sequence, attributes)` validates the source "
            "and stores\n"
            "JSON-compatible attributes. Its sequence is descriptive batch metadata "
            "and is\n"
            "independent of continuous source cursors and checkpoint epochs.",
            rust_api,
        )

    def test_getting_started_covers_packages_source_and_platforms(self) -> None:
        guide_path = ROOT / "docs/getting-started.md"
        self.assertTrue(guide_path.is_file())
        guide = guide_path.read_text(encoding="utf-8")

        for heading in (
            "## Choose an installation path",
            "## Prerequisites",
            "## Install published packages",
            "## Build and install from source",
            "## Verify the installation",
            "## Troubleshooting",
            "### Linux and WSL",
            "### Windows PowerShell",
        ):
            self.assertIn(heading, guide)

        for command in (
            "cargo build --workspace --all-features --release",
            "maturin==1.14.1",
            "UV_TOOL_DIR",
            "-delete",
            "Remove-Item",
        ):
            self.assertIn(command, guide)

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("[getting started](docs/getting-started.md)", readme)


if __name__ == "__main__":
    unittest.main()
