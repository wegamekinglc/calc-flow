"""Check a release against the request and reviewed candidate before building."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

if __package__:
    from .toolkit import git_output
    from .verify_python_release import project_configuration
else:
    from toolkit import git_output
    from verify_python_release import project_configuration

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILES = {
    "Cargo.toml",
    "Cargo.lock",
    "crates/calc-flow-connectors/Cargo.toml",
    "crates/calc-flow-python/Cargo.toml",
    "crates/calc-flow/tests/relational-consumer/Cargo.lock",
    "fuzz/Cargo.lock",
    "pyproject.toml",
    "python/calc_flow/__init__.py",
    "scripts/test_verify_python_release.py",
    "examples/notebooks/datafusion_quickstart.ipynb",
}
RELEASE_FILES = {
    "AGENTS.md",
    "CHANGELOG.md",
    "README.md",
    "crates/calc-flow/README.md",
    "examples/README.md",
    ".github/workflows/release.yml",
    ".github/workflows/release-rust.yml",
    "scripts/inspect_wheel.py",
    "scripts/test_inspect_wheel.py",
    "scripts/test_release_snapshot.py",
    "scripts/verify_release_snapshot.py",
}


def _tag_commit(root: Path, name: str) -> str:
    ref = f"refs/tags/{name}"
    if git_output(root, "cat-file", "-t", ref) != "tag":
        raise ValueError(f"{name} must be annotated")
    return git_output(root, "rev-parse", f"{ref}^{{commit}}")


def verify_snapshot(root: Path, version: str, main: str) -> None:
    """Require a merged, linear release branch with only release preparation edits."""
    base = _tag_commit(root, f"release-request-v{version}")
    candidate = _tag_commit(root, f"release-candidate-v{version}")
    if git_output(root, "rev-parse", "HEAD") != candidate:
        raise ValueError("HEAD differs from the frozen release candidate")
    if git_output(root, "merge-base", base, candidate) != base:
        raise ValueError("candidate does not descend from the release request")
    if git_output(root, "merge-base", candidate, main) != candidate:
        raise ValueError("candidate has not been merged into main")
    if git_output(root, "rev-list", "--merges", f"{base}..{candidate}"):
        raise ValueError("release preparation must not merge later changes")

    _verify_changes(root, base, candidate, version)


def _verify_changes(root: Path, base: str, candidate: str, version: str) -> None:
    original = git_output(root, "show", f"{base}:pyproject.toml")
    previous = tomllib.loads(original)["project"]["version"]
    paths = git_output(
        root, "diff", "--no-renames", "--name-only", "-z", base, candidate
    )
    for path in filter(None, paths.split("\0")):
        if path in RELEASE_FILES:
            continue
        if path.startswith("docs/") and path.endswith(".md"):
            continue
        if path in VERSION_FILES:
            before = git_output(root, "show", f"{base}:{path}")
            after = git_output(root, "show", f"{candidate}:{path}")
            if before.replace(previous, version) == after:
                continue
        raise ValueError(f"change outside release preparation: {path}")


if __name__ == "__main__":
    try:
        verify_snapshot(ROOT, project_configuration().version, "FETCH_HEAD")
    except (OSError, ValueError) as error:
        sys.exit(f"Release snapshot validation failed: {error}")
