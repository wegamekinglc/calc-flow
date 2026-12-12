from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.run_rust_coverage import (
    CLEAN_COMMAND,
    NATIVE_LIBRARY,
    OUTPUT_PATH,
    REPORT_IGNORE_ARGUMENTS,
    ROOT,
    SHOW_ENV_COMMAND,
    coverage_commands,
    instrumented_environment,
    require_connector_environment,
    run,
    run_python_suite,
)


def connector_environment() -> dict[str, str]:
    return {
        "CALC_FLOW_CONNECTOR_CONTAINERS": "1",
        "CALC_FLOW_KAFKA_BOOTSTRAP": "localhost:9092",
        "CALC_FLOW_PG_TEST_URL": "postgresql://localhost/postgres",
        "CALC_FLOW_MYSQL_TEST_URL": "mysql://localhost/calcflow",
        "CH_TEST_URL": "http://localhost:8123",
    }


class RustCoverageRunnerTests(unittest.TestCase):
    def test_combined_plan_includes_managed_mysql_with_tls_fixture(self) -> None:
        commands = coverage_commands(mysql_cdc=True)
        mysql = next(command for command in commands if "mysql_connector" in command)
        self.assertIn("mysql_cdc_managed", mysql)

    def test_compile_phase_builds_the_run_phase_package_selections(self) -> None:
        commands = coverage_commands(no_run=True)
        run_commands = coverage_commands()

        self.assertEqual(
            commands,
            (
                ("uv", "sync", "--extra", "dev", "--no-install-project"),
                (sys.executable, "scripts/run_rust_tests.py", "--no-run"),
                ("cargo", "build", "-p", "calc-flow-python"),
            ),
        )
        # Cargo unifies features per package selection, so the per-package
        # run commands would recompile rather than reuse a workspace build.
        self.assertFalse(any("--workspace" in command for command in commands))
        self.assertIn(commands[1][:2], run_commands)
        self.assertIn(commands[2], run_commands)
        self.assertFalse(any("report" in command for command in commands))

    def test_run_phase_cargo_tests_reuse_the_harness_package_selections(self) -> None:
        harness_packages = {"calc-flow", "calc-flow-connectors"}
        cargo_tests = [
            command
            for command in coverage_commands()
            if command[:2] == ("cargo", "test")
        ]

        self.assertTrue(cargo_tests)
        for command in cargo_tests:
            with self.subTest(command=command):
                self.assertNotIn("--workspace", command)
                self.assertIn("--all-features", command)
                self.assertIn(command[command.index("-p") + 1], harness_packages)

    @patch("scripts.run_rust_coverage.run_python_suite")
    @patch("scripts.run_rust_coverage.subprocess.run")
    def test_compile_phase_cleans_once_and_defers_python_execution(
        self, execute, python_suite
    ) -> None:
        execute.return_value = SimpleNamespace(
            stdout=(
                "export LLVM_PROFILE_FILE='/repo-%p.profraw'\n"
                "export CARGO_LLVM_COV=1\n"
                "export CARGO_LLVM_COV_TARGET_DIR='/repo/target'\n"
            ),
        )

        run(connector_environment(), no_run=True)

        commands = [call.args[0] for call in execute.call_args_list]
        self.assertEqual(
            commands, [SHOW_ENV_COMMAND, CLEAN_COMMAND, *coverage_commands(no_run=True)]
        )
        python_suite.assert_not_called()

    @patch("scripts.run_rust_coverage.run_python_suite")
    @patch("scripts.run_rust_coverage.subprocess.run")
    def test_run_phase_preserves_precompiled_instrumented_artifacts(
        self, execute, python_suite
    ) -> None:
        execute.return_value = SimpleNamespace(
            stdout=(
                "export LLVM_PROFILE_FILE='/repo-%p.profraw'\n"
                "export CARGO_LLVM_COV=1\n"
                "export CARGO_LLVM_COV_TARGET_DIR='/repo/target'\n"
            ),
        )

        run(connector_environment(), no_clean=True)

        self.assertNotIn(
            CLEAN_COMMAND, [call.args[0] for call in execute.call_args_list]
        )
        self.assertIn(
            (sys.executable, "scripts/run_rust_tests.py"),
            [call.args[0] for call in execute.call_args_list],
        )
        python_suite.assert_called_once()

    def test_plan_accumulates_all_real_connector_tests_before_enforcement(self) -> None:
        commands = coverage_commands()

        self.assertEqual(len(commands), 10)
        self.assertEqual(
            commands[0],
            ("uv", "sync", "--extra", "dev", "--no-install-project"),
        )
        self.assertEqual(
            commands[1],
            (sys.executable, "scripts/run_rust_tests.py"),
        )
        self.assertEqual(
            commands[2],
            ("cargo", "test", "-p", "calc-flow", "--doc", "--all-features"),
        )
        self.assertEqual(
            commands[3],
            (
                "cargo",
                "build",
                "-p",
                "calc-flow-python",
            ),
        )
        self.assertEqual(
            [
                target
                for command in commands[4:8]
                for index, target in enumerate(command)
                if index > 0 and command[index - 1] == "--test"
            ],
            [
                "kafka_connector",
                "postgresql_connector",
                "postgresql_cdc",
                "clickhouse_connector",
                "mysql_connector",
                "mysql_snapshot_cut",
            ],
        )
        for command in commands[4:8]:
            self.assertIn("--ignored", command)
        export, enforce = commands[-2:]
        self.assertEqual(export[0:3], ("cargo", "llvm-cov", "report"))
        self.assertEqual(enforce[0:3], ("cargo", "llvm-cov", "report"))
        for command in (export, enforce):
            self.assertNotIn("--all-features", command)
            self.assertNotIn("--workspace", command)
            self.assertTrue(set(REPORT_IGNORE_ARGUMENTS).issubset(command))
        self.assertNotIn("--fail-under-lines", export)
        self.assertEqual(export[-1], str(OUTPUT_PATH))
        self.assertEqual(enforce[-2:], ("--fail-under-lines", "90"))

    def test_environment_guard_names_every_missing_service(self) -> None:
        with self.assertRaisesRegex(
            SystemExit,
            "CALC_FLOW_CONNECTOR_CONTAINERS, CALC_FLOW_KAFKA_BOOTSTRAP, "
            "CALC_FLOW_MYSQL_TEST_URL, "
            "CALC_FLOW_PG_TEST_URL, CH_TEST_URL",
        ):
            require_connector_environment({})

    def test_environment_guard_rejects_disabled_container_tests(self) -> None:
        environment = connector_environment()
        environment["CALC_FLOW_CONNECTOR_CONTAINERS"] = "0"
        with self.assertRaisesRegex(SystemExit, "CALC_FLOW_CONNECTOR_CONTAINERS"):
            require_connector_environment(environment)

    @patch("scripts.run_rust_coverage.subprocess.run")
    def test_instrumented_environment_parses_only_valid_exports(self, execute) -> None:
        execute.return_value = SimpleNamespace(
            stdout=(
                "export LLVM_PROFILE_FILE='/repo-%p.profraw'\n"
                "export CARGO_LLVM_COV=1\n"
                "export CARGO_LLVM_COV_TARGET_DIR='/repo/target'\n"
            ),
        )
        base = connector_environment()

        instrumented = instrumented_environment(base)

        self.assertEqual(instrumented["LLVM_PROFILE_FILE"], "/repo-%p.profraw")
        self.assertEqual(instrumented["CARGO_LLVM_COV"], "1")
        self.assertEqual(instrumented["CARGO_LLVM_COV_TARGET_DIR"], "/repo/target")
        self.assertNotIn("LLVM_PROFILE_FILE", base)

        for invalid in ["plain text\n", "export INVALID\n", "export A='one' 'two'\n"]:
            execute.return_value = SimpleNamespace(stdout=invalid)
            with self.assertRaisesRegex(SystemExit, "invalid export"):
                instrumented_environment(base)

        execute.return_value = SimpleNamespace(
            stdout="export LLVM_PROFILE_FILE='/repo-%p.profraw'\n",
        )
        with self.assertRaisesRegex(SystemExit, "omitted required exports"):
            instrumented_environment(base)

    @patch("scripts.run_rust_coverage.run_python_suite")
    @patch("scripts.run_rust_coverage.subprocess.run")
    def test_runner_executes_the_exact_plan_in_the_repository(
        self, execute, python_suite
    ) -> None:
        environment = connector_environment()
        execute.return_value = SimpleNamespace(
            stdout=(
                "export LLVM_PROFILE_FILE='/repo-%p.profraw'\n"
                "export CARGO_LLVM_COV=1\n"
                "export CARGO_LLVM_COV_TARGET_DIR='/repo/target'\n"
            ),
        )

        run(environment)

        self.assertEqual(execute.call_count, len(coverage_commands()) + 2)
        self.assertEqual(execute.call_args_list[0].args, (SHOW_ENV_COMMAND,))
        self.assertEqual(
            execute.call_args_list[0].kwargs,
            {
                "cwd": ROOT,
                "env": environment,
                "check": True,
                "capture_output": True,
                "text": True,
            },
        )
        instrumented = {
            **environment,
            "LLVM_PROFILE_FILE": "/repo-%p.profraw",
            "CARGO_LLVM_COV": "1",
            "CARGO_LLVM_COV_TARGET_DIR": "/repo/target",
        }
        self.assertEqual(execute.call_args_list[1].args, (CLEAN_COMMAND,))
        self.assertEqual(
            execute.call_args_list[1].kwargs,
            {"cwd": ROOT, "env": instrumented, "check": True},
        )
        for call, command in zip(
            execute.call_args_list[2:],
            coverage_commands(),
            strict=True,
        ):
            self.assertEqual(call.args, (command,))
            self.assertEqual(
                call.kwargs, {"cwd": ROOT, "env": instrumented, "check": True}
            )
        python_suite.assert_called_once_with(instrumented)

    @patch("scripts.run_rust_coverage.subprocess.run")
    def test_python_suite_loads_the_unstripped_debug_extension(self, execute) -> None:
        environment = connector_environment()

        with (
            patch("scripts.run_rust_coverage.Path.is_file", return_value=True),
            patch("scripts.run_rust_coverage.shutil.copytree") as copytree,
            patch("scripts.run_rust_coverage.shutil.copy2") as copy2,
            patch("scripts.run_rust_coverage.tempfile.TemporaryDirectory") as temporary,
        ):
            temporary.return_value.__enter__.return_value = str(
                ROOT / "target" / "python-cov"
            )
            run_python_suite(environment)

        package = ROOT / "python" / "calc_flow"
        staged = ROOT / "target" / "python-cov" / "calc_flow"
        copytree.assert_called_once()
        self.assertEqual(copytree.call_args.args, (package, staged))
        copy2.assert_called_once_with(NATIVE_LIBRARY, staged / "_native.abi3.so")
        execute.assert_called_once()
        self.assertEqual(
            execute.call_args.args[0],
            (
                "uv",
                "run",
                "--no-sync",
                "pytest",
                "python/tests",
                "-q",
                "-p",
                "no:benchmark",
            ),
        )
        self.assertEqual(
            execute.call_args.kwargs["env"]["PYTHONPATH"],
            str(ROOT / "target" / "python-cov"),
        )


if __name__ == "__main__":
    unittest.main()
