from __future__ import annotations

import ast
import asyncio
import json
import re
import tomllib
import unittest
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def _has_correctness_test(path: Path) -> bool:
    module = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
        and all(arg.arg != "benchmark" for arg in node.args.args)
        for node in ast.walk(module)
    )


class BenchmarkWorkflowTests(unittest.TestCase):
    def test_only_rust_waits_for_both_builds_and_summary_requires_all_shards(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text()
        jobs = dict(
            re.findall(r"^  ([\w-]+):\n(.*?)(?=^  [\w-]+:|\Z)", workflow, re.M | re.S)
        )
        self.assertIn("needs: prepare", jobs["rust-build"])
        self.assertIn("side: [baseline, candidate]", jobs["rust-build"])
        self.assertIn("fail-fast: false", jobs["rust-build"])
        self.assertIn("needs: [prepare, build]", jobs["suite"])
        self.assertIn("steps.catalog.outputs.non_rust_matrix", jobs["prepare"])
        self.assertIn("needs: [prepare, build, rust-build]", jobs["rust"])
        self.assertIn("--shard rust --prebuilt-rust", jobs["rust"])
        self.assertIn("timeout-minutes: 360", jobs["rust"])
        self.assertIn(
            "lscpu --json > target/benchmark-results/host-cpu.json", jobs["rust"]
        )
        self.assertIn("sha256sum --check --strict", jobs["rust"])
        for side in ("baseline", "candidate"):
            self.assertIn(
                "name: benchmark-rust-build-"
                + side
                + "-${{ github.run_id }}-${{ github.run_attempt }}",
                jobs["rust"],
            )
        self.assertIn("needs: [prepare, build, suite, rust]", jobs["summary"])

    def test_rust_build_evidence_survives_skipped_measurement(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        build = workflow.split("  rust-build:\n", 1)[1].split("  rust:\n", 1)[0]
        self.assertNotIn("continue-on-error", build)
        steps = build.split("scripts.benchmark_suite build-rust", 1)[1].split(
            "      - name: "
        )
        archives = [
            step
            for step in steps
            if "actions/upload-artifact@" in step and "retention-days: 30" in step
        ]
        self.assertEqual(len(archives), 1)
        archive = archives[0]
        self.assertIn("if: always()", archive)
        self.assertIn("if-no-files-found: error", archive)
        for extension in ("json", "jsonl", "log"):
            self.assertIn(
                "target/benchmark-results/${{ matrix.side }}/**/*." + extension, archive
            )
        name = archive.split("          name: ", 1)[1].splitlines()[0]
        self.assertIn(
            "${{ matrix.side }}-${{ github.run_id }}-${{ github.run_attempt }}", name
        )
        summary = workflow.split("  summary:\n", 1)[1]
        pattern = summary.split("          pattern: ", 1)[1].splitlines()[0]
        self.assertFalse(fnmatchcase(name, pattern))

    def test_recovery_preflight_accepts_only_wheel_shards(self):
        from scripts.benchmark_suite import catalog

        workflow = (ROOT / ".github/workflows/benchmarks.yml").read_text()
        recovery = workflow.split("  suite-recovery:\n", 1)[1]
        preflight = recovery.split("- name: Install locked benchmark dependencies")[0]
        self.assertIn('shard = get_shard(os.environ["BENCHMARK_SHARD"])', preflight)
        self.assertIn('if shard["family"] not in wheel_families:', preflight)
        names = preflight.split("wheel_families = ", 1)[1].splitlines()[0]
        wheel_families = ast.literal_eval(names)
        accepted = {
            shard["id"]
            for shard in catalog.shards()
            if shard["family"] in wheel_families
        }
        self.assertEqual(
            accepted,
            {shard["id"] for shard in catalog.shards()}
            - {"connectors", "lifecycle", "rust"},
        )

    def test_generic_runner_rejects_connectors_before_loading_wheels(self):
        from scripts.benchmark_suite.__main__ import run_shard

        with self.assertRaisesRegex(ValueError, "connectors"):
            asyncio.run(run_shard(SimpleNamespace(shard="connectors")))

    def test_scheduled_pytest_covers_benchmark_correctness_modules(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text()
        commands = suite.replace("\\\n", " ").splitlines()
        scheduled = {
            word
            for command in commands
            if "-m pytest " in command and "--benchmark-only" not in command
            for word in command.split()
        }
        required = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "benchmarks").rglob("test_*.py")
            if _has_correctness_test(path)
        }
        self.assertEqual(required - scheduled, set())

    def test_finite_postgresql_snapshots_run_in_the_scheduled_suite(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = workflow.split("  postgres-batch:\n", 1)[1]
        for expected in (
            "needs: prepare",
            "ref: ${{ needs.prepare.outputs.head }}",
            "postgres:16",
            "postgres_batch_benchmark",
            "benchmarks.connectors.postgres_batch.run",
            "if: always()",
        ):
            self.assertIn(expected, job)

    def test_postgres_append_runs_with_service_in_scheduled_collection(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("  postgres-append:\n", suite)
        append = suite.split("  postgres-append:\n", 1)[1]
        job = append.split("  postgres-batch:\n", 1)[0]
        self.assertIn("needs: prepare", job)
        self.assertIn("ref: ${{ needs.prepare.outputs.head }}", job)
        self.assertIn("image: postgres:16", job)
        self.assertIn("--health-cmd pg_isready", job)
        self.assertIn("--example postgres_append_benchmark", job)
        self.assertIn("-m benchmarks.connectors.postgres_append.run", job)
        self.assertIn("--psql", job)
        self.assertIn("if: always()", job)
        for suffix in ("json", "log", "csv"):
            self.assertIn(f"target/postgres-append-benchmark/**/*.{suffix}", job)
        summary = suite.split("  summary:\n", 1)[1].split("  postgres-append:\n", 1)[0]
        self.assertIn("needs: [prepare, build, suite, rust]", summary)
        self.assertIn("pattern: benchmark-suite-*-${{ github.run_id }}-", summary)

    def test_jetstream_checkpoint_profiles_are_separate(self):
        from benchmarks.connectors.jetstream_source.run import measurement_plan

        manual = measurement_plan(periodic=False)
        periodic = measurement_plan(periodic=True)
        self.assertEqual(manual["messages"], 4)
        self.assertEqual(manual["samples"], 10)
        self.assertEqual(manual["checkpoint_policy"], "manual")
        self.assertEqual(periodic["checkpoint_policy"], "periodic")
        self.assertEqual(periodic["messages"], 1)
        self.assertEqual(periodic["samples"], 2)
        self.assertEqual(periodic["rows_per_message"], manual["rows_per_message"])
        self.assertEqual(periodic["interval_seconds"], 30)
        self.assertNotIn("interval_seconds", manual)
        self.assertNotIn("periodic", manual)

    def test_jetstream_benchmark_uses_verified_loopback_service(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = re.split(
            r"\n  [\w-]+:\n", workflow.split("  jetstream-source:\n", 1)[1], maxsplit=1
        )[0]
        self.assertIn("sha256sum -c", job)
        self.assertIn("-js -a 127.0.0.1 -p 14222", job)
        self.assertIn("--test jetstream_connector -- --test-threads=1", job)
        self.assertIn("python -m benchmarks.connectors.jetstream_source.run", job)
        self.assertIn("jetstream_source.run --periodic", job)
        self.assertIn(
            "--output target/benchmark-results/jetstream-source/periodic", job
        )
        self.assertIn("path: target/benchmark-results/jetstream-source", job)

    def test_recovery_mode_does_not_start_standard_diagnostics(self):
        workflow = (ROOT / ".github/workflows/benchmarks.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "options: [standard, dal301-groupby, suite-recovery, "
            "issue406-groupby, sparse-changelog]",
            workflow,
        )
        for job in ("sql-datafusion-paired", "sql-datafusion-matrix"):
            definition = workflow.split(f"  {job}:\n", 1)[1].split("    steps:", 1)[0]
            self.assertIn("if: inputs.mode == 'standard'", definition)
        recovery = workflow.split("  suite-recovery:\n", 1)[1]
        self.assertIn("if: inputs.mode == 'suite-recovery'", recovery)
        self.assertIn("actions: read", workflow)
        diagnostic = workflow.split("  issue406-groupby:\n", 1)[1].split(
            "  suite-recovery:\n", 1
        )[0]
        self.assertIn("if: inputs.mode == 'issue406-groupby'", diagnostic)

    def test_recovery_preserves_sealed_wheels_and_full_shard_measurement(self):
        workflow = (ROOT / ".github/workflows/benchmarks.yml").read_text(
            encoding="utf-8"
        )
        recovery = workflow.split("  suite-recovery:\n", 1)[1]
        self.assertIn(
            "name: benchmark-release-${{ inputs.shard == 'cross-section-order' "
            "&& 'rust-baseline' || 'baseline' }}-${{ inputs.release_run_id }}-"
            "${{ inputs.release_run_attempt }}",
            recovery,
        )
        self.assertIn(
            "name: benchmark-release-candidate-"
            "${{ inputs.release_run_id }}-${{ inputs.release_run_attempt }}",
            recovery,
        )
        for side in ("baseline", "candidate"):
            self.assertIn(f"--{side} target/releases/{side}/release.json", recovery)
        self.assertIn("ref: ${{ inputs.candidate_sha }}", recovery)
        self.assertIn("ref: ${{ inputs.baseline_sha }}", recovery)
        self.assertIn(
            'if manifest["git_sha"] != expected or actual != expected:', recovery
        )
        self.assertIn("--baseline-source target/base", recovery)
        self.assertIn('--shard "$BENCHMARK_SHARD"', recovery)
        self.assertIn("--require-hashes benchmarks/requirements.lock", recovery)
        self.assertIn("trap stop_monitor EXIT", recovery)
        self.assertIn("free -m", recovery)
        self.assertIn("if: always()", recovery)
        self.assertNotIn("--benchmark-disable", recovery)

    def test_parquet_replay_is_isolated_and_retains_exact_observations(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = suite.split("  parquet-replay:\n", 1)[1].split("  summary:\n", 1)[0]
        self.assertIn("needs: prepare", job)
        self.assertIn("ref: ${{ needs.prepare.outputs.head }}", job)
        self.assertIn("--require-hashes benchmarks/requirements.lock", job)
        self.assertIn("--release --locked -p calc-flow-connectors", job)
        self.assertIn('taskset -c "$PARQUET_OBSERVER_CPU"', job)
        self.assertIn('--cpu "$PARQUET_WORKER_CPU"', job)
        self.assertIn("benchmark-parquet-replay-${{ github.run_id }}", job)
        self.assertIn("target/parquet-replay/**/*.json", job)
        self.assertIn("target/parquet-replay/**/*.csv", job)
        self.assertIn("target/parquet-replay/**/*.log", job)

    def test_report_operator_shard_installs_finance_in_schedule_and_recovery(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        recovery = (
            (ROOT / ".github/workflows/benchmarks.yml")
            .read_text(encoding="utf-8")
            .split("  suite-recovery:\n", 1)[1]
        )
        self.assertIn(
            "matrix.family == 'engines' || matrix.family == 'report-operators'", suite
        )
        self.assertIn("startsWith(inputs.shard, 'report-operators-')", recovery)
        self.assertIn("benchmarks/test_report_operator_comparison.py", suite)

    def test_recovery_bounds_memory_and_preserves_resource_evidence(self):
        workflow = (ROOT / ".github/workflows/benchmarks.yml").read_text(
            encoding="utf-8"
        )
        recovery = workflow.split("  suite-recovery:\n", 1)[1]
        measurement = recovery.split(
            "- name: Run complete recovery shard with resource diagnostics\n", 1
        )[1].split("        run:", 1)[0]
        self.assertIn("shell: bash", measurement)
        for required in (
            "sudo systemd-run --wait --pipe --collect",
            "--property=MemoryHigh=10G",
            "--property=MemoryMax=12G",
            "--property=MemorySwapMax=8G",
            "--property=OOMPolicy=continue",
            'sudo systemctl stop "$recovery_unit"',
            'sudo swapoff "$recovery_swap"',
            'sudo rm -f -- "$recovery_swap" || true',
            "resource-profile/run.log",
        ):
            self.assertIn(required, recovery)
        self.assertLess(
            recovery.index("trap stop_monitor EXIT"),
            recovery.index("sudo fallocate"),
        )

    def test_mysql_binlog_driver_resolves_service_port_in_measurement_step(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = re.split(
            r"\n  [\w-]+:\n",
            workflow.split("  mysql-binlog-driver:\n", 1)[1],
            maxsplit=1,
        )[0]
        definition, steps = job.split("    steps:\n", 1)
        port = "${{ job.services.mysql.ports['3306'] }}"
        self.assertIn("          - 3306/tcp\n", definition)
        self.assertNotIn("job.services.", definition)
        measurement = steps.split(
            "- name: Verify commit semantics and measure absolute driver timings", 1
        )[1].split("      - name:", 1)[0]
        self.assertRegex(
            measurement,
            r"(?m)^        env:\n          CALC_FLOW_MYSQL_BINLOG_TEST_URL:"
            rf" mysql://[^\n]+@127\.0\.0\.1:{re.escape(port)}/",
        )
        plan = json.loads(
            (ROOT / "benchmarks/mysql-binlog-driver/plan.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertIn(
            f"timeout {plan['outer_wall_clock_budget_seconds']}s "
            "python -m scripts.benchmark_mysql_binlog_driver",
            measurement,
        )

    def test_bounded_mysql_binlog_uses_verified_tls_and_retains_each_sample(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = workflow.split("  mysql-bounded-binlog:\n", 1)[1].split("  decode:\n", 1)[
            0
        ]
        plan = json.loads(
            (ROOT / "benchmarks/mysql-binlog-driver/bounded-plan.json").read_text(
                encoding="utf-8"
            )
        )
        for marker in (
            "needs: prepare",
            "setup-tls.sh",
            "mysql@sha256:",
            "--require-secure-transport=ON",
            "--publish 127.0.0.1::3306",
            "CALC_FLOW_MYSQL_BINLOG_CA",
            "bounded-account.mysql.txt",
            "cargo test --release --locked --manifest-path "
            "benchmarks/mysql-binlog-driver/probe/Cargo.toml",
            "python -m unittest scripts.test_benchmark_mysql_bounded_binlog",
            "read -r cpu observer < <(",
            'taskset -c "$observer" timeout',
            f"timeout {plan['outer_wall_clock_budget_seconds']}s "
            "python -m scripts.benchmark_mysql_bounded_binlog",
            "path: target/benchmark-results/mysql-bounded-binlog",
            "if: always()",
        ):
            self.assertIn(marker, job)
        self.assertEqual(plan["samples"], 10)
        self.assertIsNone(plan["baseline"])

    def test_bounded_mysql_binlog_also_schedules_the_zstandard_expansion(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = workflow.split("  mysql-bounded-binlog:\n", 1)[1].split("  decode:\n", 1)[
            0
        ]
        self.assertIn("profile: [raw, zstd, changes]", job)
        self.assertIn('--profile "$PROFILE"', job)
        plan = json.loads(
            (ROOT / "benchmarks/mysql-binlog-driver/bounded-zstd-plan.json").read_text()
        )
        self.assertEqual(plan["samples"], 10)
        self.assertEqual(plan["max_window_log"], 21)
        self.assertIsNone(plan["baseline"])

    def test_bounded_mysql_binlog_schedules_xid_gate_replay_and_isolated_grants(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = workflow.split("  mysql-bounded-binlog:\n", 1)[1].split("  decode:\n", 1)[
            0
        ]
        self.assertIn('if [[ "$PROFILE" == changes ]]', job)
        self.assertIn("bounded-changes-account.mysql.txt", job)
        plan = json.loads(
            (
                ROOT / "benchmarks/mysql-binlog-driver/bounded-changes-plan.json"
            ).read_text()
        )
        self.assertEqual(plan["samples"], 10)
        self.assertEqual(plan["verified_changes"], 24)
        self.assertIsNone(plan["baseline"])

    def test_bounded_mysql_binlog_fixture_grants_only_the_probe_table(self):
        fixture = ROOT / "benchmarks/mysql-binlog-driver/bounded-account.mysql.txt"
        self.assertTrue(fixture.is_file())
        statements = fixture.read_text(encoding="utf-8").upper()
        self.assertIn(
            "GRANT CREATE, DROP, INSERT, SELECT ON "
            "CALCFLOW.CALC_FLOW_BOUNDED_BINLOG_PROBE",
            statements,
        )
        self.assertNotIn("GRANT ALL", statements)
        self.assertNotIn("PROCESS ON", statements)

    def test_dependency_lock_excludes_the_current_workspace_distribution(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
            "project"
        ]["name"]
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn(f"--no-emit-package {project} \\", suite)
        lock = (ROOT / "benchmarks/requirements.lock").read_text(encoding="utf-8")
        self.assertIn(f"--no-emit-package {project} ", lock)
        self.assertFalse(any(line.startswith("-e ") for line in lock.splitlines()))

    def test_shared_lock_verification_pins_the_project_python(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        version = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
        verify = suite.split("- name: Verify locked dependencies", 1)[1]
        shared = verify.split("--output-file benchmarks/requirements.lock", 1)[0]
        # The Finance-Python step installs 3.9 first; an unpinned compile would
        # resolve the shared lock for that interpreter and fail.
        self.assertIn(f"--python-version {version}", shared)
        lock = (ROOT / "benchmarks/requirements.lock").read_text(encoding="utf-8")
        self.assertIn(f"--python-version {version}", lock.splitlines()[1])

    def test_clickhouse_arrow_is_in_scheduled_collection(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("  clickhouse-arrow:\n", suite)
        job = suite.split("  clickhouse-arrow:\n", 1)[1].split("  prepare:\n", 1)[0]
        self.assertIn("needs: prepare", job)
        self.assertIn("ref: ${{ needs.prepare.outputs.head }}", job)
        self.assertIn("clickhouse/clickhouse-server:24.12", job)
        self.assertIn("fail-fast: false", job)
        self.assertIn("profile: [scalar, decimal]", job)
        self.assertIn("CLICKHOUSE_PROFILE: ${{ matrix.profile }}", job)
        self.assertIn("--example clickhouse_arrow_benchmark", job)
        self.assertIn("--require-hashes benchmarks/requirements.lock", job)
        self.assertIn("-m benchmarks.connectors.clickhouse_arrow.run", job)
        self.assertNotIn("for profile in scalar decimal", job)
        self.assertIn('--profile "$CLICKHOUSE_PROFILE"', job)
        self.assertIn(
            '--output "target/clickhouse-arrow-benchmark/$CLICKHOUSE_PROFILE"', job
        )
        self.assertIn('profile = os.environ["CLICKHOUSE_PROFILE"]', job)
        self.assertIn('taskset -c "$observer"', job)
        self.assertIn(
            "name: benchmark-clickhouse-arrow-${{ matrix.profile }}-"
            "${{ github.run_id }}",
            job,
        )
        self.assertIn("target/clickhouse-arrow-benchmark/**/*.json", job)
        self.assertIn("target/clickhouse-arrow-benchmark/**/*.csv", job)
        self.assertIn("target/clickhouse-arrow-benchmark/**/*.log", job)

    def test_finance_python_dependencies_use_a_python_39_hash_lock(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        finance_install = suite.split(
            "- name: Install pinned Finance-Python in Python 3.9\n", 1
        )[1].split("      - uses: actions/download-artifact@", 1)[0]
        self.assertIn(
            "uv pip sync --python target/finance-python-venv/bin/python",
            finance_install,
        )
        self.assertIn(
            "--require-hashes benchmarks/finance-python-requirements.lock",
            finance_install,
        )
        self.assertNotIn("uv pip install", finance_install.split("git clone", 1)[0])
        lock = (ROOT / "benchmarks/finance-python-requirements.lock").read_text(
            encoding="utf-8"
        )
        self.assertIn("--hash=sha256:", lock)

    def test_paired_outputs_anchor_at_workspace_root(self):
        workflow = (ROOT / ".github/workflows/benchmarks.yml").read_text(
            encoding="utf-8"
        )
        paired = workflow.split("  sql-datafusion-paired:\n", 1)[1].split(
            "  sql-datafusion-matrix:\n", 1
        )[0]
        # `cargo bench -p calc-flow` runs the harness from the package root, so
        # a relative --output escapes the workspace-root report directory.
        self.assertNotIn('--output "benchmark-results/', paired)
        self.assertIn(
            '--output "${{ github.workspace }}/benchmark-results/sql-datafusion/',
            paired,
        )

    def test_finite_kafka_benchmark_uses_an_isolated_delete_policy_topic(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = re.split(
            r"\n  [\w-]+:\n", workflow.split("  kafka-history:\n", 1)[1], maxsplit=1
        )[0]
        definition, steps = job.split("    steps:\n", 1)
        self.assertNotIn("job.services.", definition)
        self.assertIn("image: mirror.gcr.io/apache/kafka:3.9.0", definition)
        self.assertIn("KAFKA_HISTORY_CONTAINER: ${{ job.services.kafka.id }}", steps)
        self.assertIn(
            "--partitions 2 --replication-factor 1 --config cleanup.policy=delete",
            steps,
        )
        plan = json.loads(
            (ROOT / "benchmarks/connectors/kafka_history/plan.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertIn(
            f"timeout {plan['wall_clock_budget_seconds']}s "
            'taskset -c "$observer" python -m benchmarks.connectors.kafka_history.run',
            steps,
        )
        self.assertIn("path: target/benchmark-results/kafka-history", steps)

    def test_paired_sql_datafusion_reports_upload_even_after_failure(self):
        workflow = (ROOT / ".github/workflows/benchmarks.yml").read_text(
            encoding="utf-8"
        )
        paired = workflow.split("  sql-datafusion-paired:\n", 1)[1].split(
            "  sql-datafusion-matrix:\n", 1
        )[0]
        upload = paired.split("- name: Upload SQL/DataFusion reports\n", 1)[1]
        # P1 gate failures must still leave the measured JSON evidence behind.
        self.assertIn("if: always()", upload)

    def test_matrix_sql_datafusion_reports_upload_even_after_failure(self):
        workflow = (ROOT / ".github/workflows/benchmarks.yml").read_text(
            encoding="utf-8"
        )
        matrix = workflow.split("  sql-datafusion-matrix:\n", 1)[1].split(
            "  dal301-profile-build:\n", 1
        )[0]
        upload = matrix.split("- name: Upload SQL/DataFusion matrix reports\n", 1)[1]
        # Stability-gate failures must still leave the measured screening and
        # candidate JSON behind for tolerance recalibration.
        self.assertIn("if: always()", upload)

    def test_sql_datafusion_paired_runs_use_two_warmups(self):
        workflow = (ROOT / ".github/workflows/benchmarks.yml").read_text(
            encoding="utf-8"
        )
        paired = workflow.split("  sql-datafusion-paired:\n", 1)[1].split(
            "  sql-datafusion-matrix:\n", 1
        )[0]
        self.assertIn("--warmups 2", paired)

    def test_kafka_ready_batching_is_scheduled(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = workflow.split("  kafka-ready:\n", 1)[1]
        for text in (
            "needs: prepare",
            "ref: ${{ needs.prepare.outputs.head }}",
            "apache/kafka:3.9.0",
            '--partitions "$KAFKA_BENCH_PARTITIONS"',
            "profile: paired",
            "profile: ordinary",
            "profile: single",
            "KAFKA_BENCH_PARTITIONS",
            '--profile "$KAFKA_BENCH_PROFILE"',
            "kafka_ready_benchmark",
            "benchmarks.connectors.kafka_ready.run",
            "if: always()",
        ):
            self.assertIn(text, job)

    def test_kafka_avro_wire_comparison_is_scheduled(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = workflow.split("  kafka-avro:\n", 1)[1].split("  build:\n", 1)[0]
        for text in (
            "needs: prepare",
            "ref: ${{ needs.prepare.outputs.head }}",
            "redpandadata/redpanda@sha256:",
            "--schema-registry-addr 0.0.0.0:19618",
            "benchmarks/connectors/kafka_avro/requirements.lock",
            "kafka_ready_benchmark",
            "benchmarks.connectors.kafka_avro.run",
            "target/kafka-avro-benchmark/**/*.json",
            "if: always()",
            "retention-days: 30",
        ):
            self.assertIn(text, job)

    def test_complete_suite_runs_twice_daily_outside_regular_ci(self):
        linux = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        self.assertNotIn("benchmark-smoke:", linux)
        self.assertNotIn("BENCHMARK_RESULT", linux)
        self.assertNotIn("uses: ./.github/workflows/benchmark-suite.yml", linux)
        self.assertNotIn("cargo bench", linux)

        benchmarks = (ROOT / ".github/workflows/benchmarks.yml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("uses: ./.github/workflows/benchmark-suite.yml", benchmarks)

        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn('cron: "0 22 * * *"', suite)
        self.assertIn('cron: "0 10 * * *"', suite)
        self.assertIn("workflow_call:", suite)
        self.assertIn("scripts.benchmark_suite catalog", suite)
        self.assertIn("fromJSON(needs.prepare.outputs.matrix)", suite)
        self.assertIn("fail-fast: false", suite)

    def test_regular_ci_does_not_build_or_run_benchmark_targets(self):
        for name in ("ci-linux.yml", "ci-windows.yml"):
            workflow = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
            with self.subTest(workflow=name):
                self.assertNotIn("benchmarks/test_warm_stream.py", workflow)
                self.assertNotIn("Verify streaming performance controllers", workflow)
                self.assertNotIn("--all-targets", workflow)

        rust_harness = (ROOT / "scripts/run_rust_tests.py").read_text(encoding="utf-8")
        self.assertNotIn('"--bench"', rust_harness)
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("matrix.id == 'warm-10'", suite)
        self.assertIn("benchmarks/test_warm_stream.py -q", suite)
        for module in (
            "scripts.test_profile_warm_stream",
            "scripts.test_performance_plan",
            "scripts.test_entity_parallel_inventory",
        ):
            self.assertIn(module, suite)

    def test_issue406_tests_use_installed_dependencies(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        prepare = suite.split("  build:", 1)[0]
        installed = suite.split(
            "      - name: Verify benchmark controllers and warm-stream scenarios", 1
        )[1].split("      - name:", 1)[0]
        for module in (
            "scripts.test_issue406_fresh_runner",
            "scripts.test_issue406_fresh_v3",
            "scripts.test_issue406_run",
            "scripts.test_issue406_measurement",
            "scripts.test_issue406_milestone",
            "scripts.test_issue406_sources",
            "scripts.test_interval_acceptance",
        ):
            with self.subTest(module=module):
                self.assertNotIn(module, prepare)
                self.assertIn(module, installed)

    def test_array_and_profiling_guards_use_installed_dependencies(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        prepare = suite.split("  build:", 1)[0]
        native = suite.split("- name: Verify native Array benchmark scenarios\n", 1)[
            1
        ].split("      - name:", 1)[0]
        warm = suite.split(
            "- name: Verify benchmark controllers and warm-stream scenarios\n", 1
        )[1].split("      - name:", 1)[0]
        self.assertNotIn("scripts.test_native_array_benchmarks", prepare)
        self.assertNotIn("test_profile_warm_stream_p3", prepare)
        self.assertNotIn("scripts.test_profile_checkpoint_v4", prepare)
        self.assertIn("scripts.test_profile_checkpoint_v4", warm)
        self.assertIn("if: matrix.id == 'python-overhead'", native)
        self.assertIn("target/releases/candidate/*.whl", native)
        self.assertIn("-m unittest scripts.test_native_array_benchmarks", native)
        self.assertIn("if: matrix.id == 'warm-10'", warm)
        self.assertIn(
            "-m pytest \\\n            scripts/test_profile_warm_stream_p3.py -q", warm
        )

    def test_script_tests_run_in_the_matching_workflow(self):
        linux = (ROOT / ".github/workflows/ci-linux.yml").read_text(encoding="utf-8")
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        rust_release = (ROOT / ".github/workflows/release-rust.yml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("unittest discover", linux)
        self.assertNotIn("scripts.test_benchmark_", linux)
        for module in (
            "scripts.test_run_rust_tests",
            "scripts.test_verify_python_release",
            "scripts.test_verify_security_gates",
        ):
            self.assertIn(module, linux)

        expected = {
            f"scripts.{path.stem}" for path in (ROOT / "scripts").glob("test_*.py")
        }
        # Shared build collectors must fail PR CI before scheduled preflight.
        shared = {"scripts.test_release_collectors"}
        for workflow in (linux, suite):
            for module in shared:
                self.assertEqual(workflow.count(module), 1)
        references = re.findall(
            r"scripts(?:\.test_[a-z0-9_]+|/test_[a-z0-9_]+\.py)",
            linux + suite + rust_release,
        )
        counts = Counter(
            name.replace("/", ".").removesuffix(".py") for name in references
        )
        self.assertEqual(
            counts, {module: 2 if module in shared else 1 for module in expected}
        )

    def test_risingwave_tests_use_their_required_environments(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        prepare = suite.split("  build:", 1)[0]
        self.assertIn("scripts.test_risingwave_isolation", prepare)
        self.assertNotIn("scripts.test_risingwave_comparison", prepare)
        comparison = suite.split(
            "      - name: Verify RisingWave comparison support\n", 1
        )[1].split("      - name:", 1)[0]
        for required in (
            "if: matrix.id == 'warm-10'",
            "uv venv target/risingwave-test-venv",
            "uv pip sync --python target/risingwave-test-venv/bin/python",
            "benchmarks/risingwave/requirements.lock",
            "uv pip install --python target/risingwave-test-venv/bin/python --no-deps",
            "target/releases/candidate/*.whl",
            'python -c "import calc_flow, numpy, psutil, psycopg, pyarrow"',
            "python -m unittest scripts.test_risingwave_comparison",
        ):
            with self.subTest(required=required):
                self.assertIn(required, comparison)

    def test_retained_script_checks_are_collected_by_unittest(self):
        checks = unittest.defaultTestLoader.loadTestsFromName(
            "scripts.test_retained_benchmark_suite"
        )
        self.assertGreaterEqual(checks.countTestCases(), 9)

    def test_retained_adapter_checks_run_in_the_benchmark_workflow(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        adapters = suite.split(
            "- name: Verify locked dependencies and benchmark adapters\n", 1
        )[1].split("      - name:", 1)[0]
        self.assertIn("benchmarks/test_retained_stream.py", adapters)
        self.assertIn("-m pytest", adapters)
        self.assertIn("POLARS_MAX_THREADS=4", adapters)
        self.assertIn("TOKIO_WORKER_THREADS=4", adapters)
        self.assertNotIn("POLARS_MAX_THREADS=32", adapters)
        self.assertNotIn("TOKIO_WORKER_THREADS=32", adapters)

    def test_sql_benchmarks_use_only_serial_and_four_thread_profiles(self):
        suite = (ROOT / ".github/workflows/benchmarks.yml").read_text(encoding="utf-8")
        self.assertNotIn("p32-saturation", suite)
        profile_loop = "for profile in serial-control matched-adaptive attribution; do"
        self.assertEqual(suite.count(profile_loop), 2)

    def test_complete_suite_is_the_only_scheduled_benchmark_workflow(self):
        diagnostics = (ROOT / ".github/workflows/benchmarks.yml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("  schedule:\n", diagnostics)
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        schedule = suite.split("  schedule:\n", 1)[1].split("  workflow_call:\n", 1)[0]
        self.assertEqual(
            [line.strip() for line in schedule.splitlines() if "cron:" in line],
            ['- cron: "0 22 * * *"', '- cron: "0 10 * * *"'],
        )

    def test_transactional_next_epoch_cancellation_is_scheduled(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("  checkpoint-next-epoch-cancel:\n", workflow)
        job = workflow.split("  checkpoint-next-epoch-cancel:\n", 1)[1].split(
            "\n  summary:\n", 1
        )[0]
        for evidence in (
            "needs: prepare",
            "ref: ${{ needs.prepare.outputs.head }}",
            "--locked -p calc-flow --lib --no-run",
            "benchmark_next_epoch_cancellation_cleanup",
            "--exact --ignored --nocapture",
            "NEXT_EPOCH_CANCEL_BENCHMARK ",
            'len(result["cancel_to_join_ns"]) != 10',
            "if: always()",
            "benchmark-checkpoint-next-epoch-cancel-${{ github.run_id }}",
        ):
            self.assertIn(evidence, job)
        self.assertNotIn("workflow_dispatch", job)

    def test_scheduled_stream_parquet_parts_preserves_external_evidence(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = suite.split("  stream-parquet-parts:\n", 1)[1].split("  summary:\n", 1)[0]
        self.assertIn("needs: prepare", job)
        self.assertIn("needs.prepare.outputs.head", job)
        self.assertIn("--example stream_parquet_parts_benchmark", job)
        self.assertIn("-m benchmarks.connectors.stream_parquet_parts.run", job)
        self.assertIn("if: always()", job)
        self.assertIn("benchmark-stream-parquet-parts-", job)
        self.assertIn("target/stream-part-evidence/**/*.json", job)

    def test_final_tables_and_artifacts_are_emitted_on_failure(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        summary = suite.split("  summary:\n", 1)[1]
        self.assertIn("if: always()", summary)
        self.assertIn("needs: [prepare, build, suite, rust]", summary)
        self.assertIn("--github-summary", summary)
        self.assertIn("--expected-base", summary)
        self.assertIn("--expected-head", summary)
        self.assertIn("retention-days: 30", suite)
        self.assertIn("name: Retain every measured result", suite)

    def test_scheduled_baseline_provenance_reaches_the_final_report(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        prepare = suite.split("  prepare:\n", 1)[1].split("  build:\n", 1)[0]
        outputs = prepare.split("    outputs:\n", 1)[1].split("    steps:\n", 1)[0]
        for key in ("base", "head", "baseline_kind", "baseline_ref", "rust_base"):
            self.assertIn(f"{key}: ${{{{ steps.refs.outputs.{key} }}}}", outputs)
        checkout = prepare.split("      - uses: actions/checkout@", 1)[1].split(
            "      - uses:", 1
        )[0]
        # Full history also fetches every tag, which the release lookup needs.
        self.assertIn("fetch-depth: 0", checkout)
        refs = prepare.split("- name: Resolve exact baseline and candidate\n", 1)[
            1
        ].split("      - name:", 1)[0]
        self.assertIn("BENCHMARK_EVENT: ${{ github.event_name }}", refs)
        dispatch = suite.split("  workflow_dispatch:\n", 1)[1].split("permissions:", 1)[
            0
        ]
        option = dispatch.split("      scheduled_baseline:\n", 1)[1].split(
            "      baseline_sha:", 1
        )[0]
        self.assertIn("type: boolean", option)
        self.assertIn("default: false", option)
        self.assertIn(
            "BENCHMARK_SCHEDULED_BASELINE: ${{ inputs.scheduled_baseline }}", refs
        )

        self.assertIn(
            "BENCHMARK_BASE_SHA: ${{ inputs.baseline_sha || "
            "github.event.pull_request.base.sha || github.event.before }}",
            refs,
        )
        summary = suite.split("  summary:\n", 1)[1]
        self.assertIn(
            "BASELINE_KIND: ${{ needs.prepare.outputs.baseline_kind }}", summary
        )
        self.assertIn(
            "BASELINE_REF: ${{ needs.prepare.outputs.baseline_ref }}", summary
        )
        self.assertIn(
            "EXPECTED_RUST_BASE: ${{ needs.prepare.outputs.rust_base }}", summary
        )
        self.assertIn(
            '--baseline-kind "$BASELINE_KIND" --baseline-ref "$BASELINE_REF"',
            summary,
        )
        self.assertIn('--expected-rust-base "$EXPECTED_RUST_BASE"', summary)

    def test_scheduled_shards_measure_against_the_selected_baseline(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        build = suite.split("  build:\n", 1)[1].split("  suite:\n", 1)[0]
        self.assertIn("side: [baseline, candidate, rust-baseline]", build)
        self.assertIn(
            "ref: ${{ matrix.side == 'baseline' && needs.prepare.outputs.base "
            "|| matrix.side == 'rust-baseline' && needs.prepare.outputs.rust_base "
            "|| needs.prepare.outputs.head }}",
            build,
        )
        measured = suite.split("  suite:\n", 1)[1].split("  summary:\n", 1)[0]
        rust = suite.split("  rust:\n", 1)[1].split("  suite:\n", 1)[0]
        self.assertIn("ref: ${{ needs.prepare.outputs.rust_base }}", rust)
        self.assertIn(
            "name: benchmark-release-rust-baseline-${{ github.run_id }}-", rust
        )
        self.assertIn("path: target/releases/baseline", rust)
        first_parent = "matrix.family == 'cross-section-order'"
        release = "matrix.family != 'cross-section-order'"
        self.assertIn(
            f"ref: ${{{{ {first_parent} && needs.prepare.outputs.rust_base "
            "|| needs.prepare.outputs.base }}",
            measured,
        )
        self.assertIn(
            f"if: {release}\n        with:\n"
            "          name: benchmark-release-baseline-${{ github.run_id }}-",
            measured,
        )
        self.assertIn(
            f"if: {first_parent}\n        with:\n"
            "          name: benchmark-release-rust-baseline-${{ github.run_id }}-",
            measured,
        )
        self.assertIn("path: target/releases/baseline", measured)

    def test_measurements_use_release_wheels_and_exact_base_head(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("side: [baseline, candidate, rust-baseline]", suite)
        self.assertIn("scripts.benchmark_suite build", suite)
        self.assertIn("--baseline", suite)
        self.assertIn("--candidate", suite)
        self.assertIn("--require-hashes benchmarks/requirements.lock", suite)
        self.assertNotIn("--benchmark-disable", suite)

    def test_decode_benchmark_runs_beside_the_rust_shard(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        measured = re.split(
            r"^  [\w-]+:\n", suite.split("  suite:\n", 1)[1], maxsplit=1, flags=re.M
        )[0]
        # The informational Kafka build stays off the Rust shard's timed path.
        self.assertNotIn("--lib perf::", measured)
        self.assertIn("if: matrix.family == 'connectors'", measured)
        self.assertIn("-m scripts.benchmark_suite connectors", measured)
        self.assertIn(
            "--example connector_benchmark --example local_source_benchmark", measured
        )
        self.assertIn("target/benchmark-results/connectors/**/*.csv", measured)
        connector_build = measured.split(
            "      - name: Build native connector adapters", 1
        )[1]
        connector_build = connector_build.split("      - name:", 1)[0]
        self.assertIn("if: matrix.family == 'connectors'", connector_build)
        self.assertIn("libcurl", connector_build)
        self.assertNotIn("libcurl", measured.replace(connector_build, ""))
        decode = suite.split("  decode:\n", 1)[1].split("  summary:\n", 1)[0]
        self.assertIn("needs: prepare", decode)
        self.assertIn("ref: ${{ needs.prepare.outputs.head }}", decode)
        self.assertIn("- name: Ensure libcurl headers for vendored librdkafka", decode)
        self.assertIn(
            "cargo test -p calc-flow-connectors --features kafka --lib perf::",
            decode,
        )
        self.assertIn("--release -- --ignored --nocapture", decode)
        self.assertIn("tee target/benchmark-results/decode-throughput/run.log", decode)
        # The summary ingests only benchmark-suite-* shard artifacts and
        # carries no decode verdict.
        self.assertIn(
            "name: benchmark-decode-throughput-${{ github.run_id }}"
            "-${{ github.run_attempt }}",
            decode,
        )
        summary = suite.split("  summary:\n", 1)[1]
        self.assertIn("needs: [prepare, build, suite, rust]", summary)

    def test_mysql_snapshot_cut_runs_with_the_daily_mysql_service(self):
        workflow = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        job = re.split(
            r"\n  [\w-]+:\n", workflow.split("  batch-mysql:\n", 1)[1], maxsplit=1
        )[0]
        self.assertIn(
            "if ! command -v mysql; then\n"
            "            sudo apt-get update\n"
            "            sudo apt-get install -y --no-install-recommends mysql-client\n"
            "          fi",
            job,
        )
        for evidence in (
            "image: mysql:8.4",
            "fail-fast: false",
            "- profile: finite",
            "- profile: snapshot-cut",
            "example: mysql_snapshot_cut_benchmark",
            "FLUSH_TABLES, REPLICATION CLIENT",
            "-m benchmarks.connectors.mysql_snapshot_cut.run",
            "--output target/mysql-benchmark/snapshot-cut",
            "MySQL initial snapshot cut",
            "target/mysql-benchmark/**/*.tsv",
            "target/mysql-benchmark/**/*.arrow",
        ):
            self.assertIn(evidence, job)
        self.assertEqual(job.count("if: matrix.profile == 'finite'"), 2)
        self.assertEqual(job.count("if: matrix.profile == 'snapshot-cut'"), 3)
        self.assertIn("-${{ github.run_attempt }}-${{ matrix.profile }}", job)

    def test_mysql_managed_cdc_runs_in_scheduled_benchmark_collection(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("  mysql-managed-cdc:\n", suite)
        job = re.split(
            r"\n  [\w-]+:\n", suite.split("  mysql-managed-cdc:\n", 1)[1], maxsplit=1
        )[0]
        for required in (
            "ref: ${{ needs.prepare.outputs.head }}",
            "--require-hashes benchmarks/requirements.lock",
            "--features mysql-cdc",
            "--example mysql_managed_cdc_benchmark",
            "bash benchmarks/connectors/mysql_managed_cdc/prepare-fixture.sh",
            "-m benchmarks.connectors.mysql_managed_cdc.run",
            "--output target/mysql-managed-cdc-benchmark/profile",
            "--observer-cpu",
            "if: always()",
            "path: target/mysql-managed-cdc-benchmark/",
        ):
            self.assertIn(required, job)
        fixture = (
            ROOT / "benchmarks/connectors/mysql_managed_cdc/prepare-fixture.sh"
        ).read_text(encoding="utf-8")
        for variable in (
            "CALC_FLOW_MYSQL_CDC_BENCH_URL",
            "CALC_FLOW_MYSQL_CDC_BENCH_SQL_URL",
            "CALC_FLOW_MYSQL_CDC_BENCH_TLS_CA",
        ):
            self.assertIn(variable, fixture)

    def test_batch_mysql_collect_runs_in_scheduled_benchmark_collection(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        connector = suite.split("  batch-mysql:\n", 1)[1].split(
            "  mysql-binlog-driver:\n", 1
        )[0]
        self.assertIn("image: mysql:8.4", connector)
        self.assertIn("ref: ${{ needs.prepare.outputs.head }}", connector)
        self.assertIn("--require-hashes benchmarks/requirements.lock", connector)
        self.assertIn("example: batch_mysql_benchmark", connector)
        self.assertIn('--features mysql --example "$MYSQL_BENCH_EXAMPLE"', connector)
        self.assertIn("-m benchmarks.connectors.batch_mysql.run", connector)
        self.assertIn('taskset -c "$MYSQL_OBSERVER_CPU"', connector)
        self.assertIn('--cpus "$MYSQL_ENGINE_CPU"', connector)
        self.assertIn("benchmark-batch-mysql-${{ github.run_id }}", connector)
        self.assertIn("target/mysql-benchmark/**/*.tsv", connector)
        self.assertIn("target/mysql-benchmark/**/*.mysql.txt", connector)

    def test_batch_file_profiles_are_measured_in_scheduled_collection(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("  batch-parquet:\n", suite)
        connector = suite.split("  batch-parquet:\n", 1)[1].split("  summary:\n", 1)[0]
        self.assertIn("needs: [prepare, build]", connector)
        self.assertIn("profile: [native, python]", connector)
        self.assertIn("input_format: [parquet, csv, ndjson, ipc]", connector)
        self.assertIn("fail-fast: false", connector)
        self.assertIn("ref: ${{ needs.prepare.outputs.head }}", connector)
        self.assertIn("--require-hashes benchmarks/requirements.lock", connector)
        self.assertIn("--example batch_parquet_benchmark", connector)
        self.assertIn("benchmark-release-candidate-${{ github.run_id }}", connector)
        self.assertIn("load_release", connector)
        self.assertIn("sha256_file(Path(_native.__file__))", connector)
        self.assertIn("--binary target/", connector)
        self.assertIn("--python target/benchmark-venv/bin/python", connector)
        self.assertIn("os.sched_getaffinity(0)", connector)
        self.assertIn('taskset -c "$CONNECTOR_OBSERVER_CPU"', connector)
        self.assertIn('--cpus "$CONNECTOR_ENGINE_CPU"', connector)
        self.assertEqual(connector.count('--input-format "$CONNECTOR_INPUT_FORMAT"'), 2)
        self.assertIn("if: always()", connector)
        self.assertIn(
            "benchmark-batch-${{ matrix.input_format }}-${{ matrix.profile }}-",
            connector,
        )
        for suffix in ("json", "log", "csv"):
            self.assertIn(f"target/connector-benchmark/**/*.{suffix}", connector)
        summary = suite.split("  summary:\n", 1)[1]
        self.assertIn("needs: [prepare, build, suite, rust]", summary)
        self.assertIn("pattern: benchmark-suite-*-${{ github.run_id }}-", summary)

    def test_s3_profiles_run_independently_with_live_checks_and_raw_evidence(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        remainder = suite.split("  batch-s3:\n", 1)[1]
        job = re.split(r"\n  [a-z][a-z0-9-]*:\n", remainder, maxsplit=1)[0]
        header, steps = job.split("    steps:\n", 1)
        self.assertIn("fail-fast: false", header)
        self.assertEqual(
            re.findall(r"^          - profile: ([a-z-]+)$", header, re.MULTILINE),
            ["batch", "stream", "manifest-sink", "multipart-sink"],
        )
        for profile, driver, worker, live_test, output in (
            ("batch", "batch_s3", "batch_s3_benchmark", "finite_s3", "profile"),
            ("stream", "stream_s3", "stream_s3_benchmark", "stream_s3", "stream"),
            (
                "manifest-sink",
                "s3_manifest_sink",
                "s3_manifest_sink_benchmark",
                "s3_manifest_sink",
                "manifest-sink",
            ),
            (
                "multipart-sink",
                "s3_multipart_sink",
                "s3_manifest_sink_benchmark",
                "s3_manifest_sink",
                "multipart-sink",
            ),
        ):
            self.assertIn(
                f"- profile: {profile}\n"
                f"            driver: {driver}\n"
                f"            worker: {worker}\n"
                f"            live_test: {live_test}\n"
                f"            output: {output}\n",
                header,
            )
        for required in (
            "ref: ${{ needs.prepare.outputs.head }}",
            "--require-hashes benchmarks/requirements.lock",
            "sha256sum --check",
            "--address 127.0.0.1:19354",
            "cargo test --release --locked -p calc-flow-connectors --features s3",
            '--test "$S3_LIVE_TEST"',
            '-m "benchmarks.connectors.$S3_DRIVER.run"',
            'if [ "$S3_PROFILE" = stream ]; then',
            "benchmarks.connectors.stream_s3.verify_ranges",
            "if: always()",
            "benchmark-batch-s3-${{ matrix.profile }}-",
            "target/s3-benchmark/**/*.json",
            "target/s3-benchmark/**/*.xml",
        ):
            self.assertIn(required, steps)

    def test_finite_clickhouse_is_in_scheduled_collection(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("  batch-clickhouse:\n", suite)
        job = suite.split("  batch-clickhouse:\n", 1)[1].split("  summary:\n", 1)[0]
        self.assertIn("needs: prepare", job)
        self.assertIn("ref: ${{ needs.prepare.outputs.head }}", job)
        self.assertIn("clickhouse/clickhouse-server:24.12", job)
        self.assertIn("--example batch_clickhouse_benchmark", job)
        self.assertIn("--require-hashes benchmarks/requirements.lock", job)
        self.assertIn("-m benchmarks.connectors.batch_clickhouse.run", job)
        self.assertIn('taskset -c "$observer"', job)
        self.assertIn("benchmark-batch-clickhouse-${{ github.run_id }}", job)
        for extension in ("json", "csv", "log"):
            self.assertIn(f"target/batch-clickhouse-benchmark/**/*.{extension}", job)

    def test_large_shard_budgets_cover_complete_measurements(self):
        suite = (ROOT / ".github/workflows/benchmark-suite.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "timeout-minutes: ${{ matrix.id == 'engines-10000000' && 360 || 180 }}",
            suite,
        )


if __name__ == "__main__":
    unittest.main()
