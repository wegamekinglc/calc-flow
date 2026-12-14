"""Bind the common measuring harness and dependency lock to every shard."""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def locked_versions() -> dict[str, str]:
    """Return the pinned package versions from the benchmark requirements lock."""
    versions = {}
    for line in (
        (ROOT / "benchmarks/requirements.lock").read_text(encoding="utf-8").splitlines()
    ):
        if not line or line[0].isspace() or line.startswith("#"):
            continue
        name, marker, rest = line.partition("==")
        if not marker:
            continue
        versions[name.strip().lower()] = rest.split("\\", 1)[0].strip()
    return versions


def harness_sha256() -> str:
    paths = [
        *ROOT.glob("scripts/benchmark_suite/*.py"),
        *ROOT.glob("scripts/benchmark_suite/*.mjs"),
        *ROOT.glob("benchmarks/engine_*.py"),
        *ROOT.glob("benchmarks/report_operator_*.py"),
        *(
            file
            for file in (ROOT / "benchmarks/connectors").iterdir()
            if file.suffix in {".py", ".json", ".sh", ".sql", ".toml", ".txt"}
        ),
        ROOT / "benchmarks/finance_python_rolling_runner.py",
        ROOT / "benchmarks/native_memory_profile.py",
        ROOT / "benchmarks/finance-python-requirements.lock",
        ROOT / "benchmarks/warm_stream.py",
        ROOT / "benchmarks/rolling_indicator_comparison.py",
        ROOT / "benchmarks/requirements.lock",
        ROOT / "benchmarks/rust-workload-migrations.json",
        ROOT / "benchmarks/rust-dependency-migrations.json",
        ROOT / "benchmarks/support.py",
        ROOT / "scripts/profile_warm_stream.py",
        ROOT / "scripts/toolkit.py",
        ROOT / "scripts/verify_sql_datafusion_performance.py",
        ROOT / "scripts/verify_stream_lifecycle_evidence.py",
        ROOT / "scripts/write_criterion_provenance.py",
    ]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()
