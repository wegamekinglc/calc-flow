from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.toolkit import git_output
from scripts.verify_release_snapshot import verify_snapshot

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2026.12.13"


class ReleasePreparationTests(unittest.TestCase):
    def test_linux_v3_build_preserves_symbols_and_runner_owned_output(self) -> None:
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        job = workflow.split("  v3-wheels:\n", 1)[1].split("  sdist:\n", 1)[0]
        preparation = job.split("uses: PyO3/maturin-action@", 1)[0]
        self.assertIn("mkdir v3-source/dist", preparation)
        self.assertIn("strip = false", preparation)
        self.assertIn("v3-source/pyproject.toml", preparation)


class ReleaseSnapshotTests(unittest.TestCase):
    def git(self, *args: str) -> str:
        return git_output(self.root, *args)

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Release test")
        self.git("config", "user.email", "release@example.invalid")
        self.commit("pyproject.toml", '[project]\nversion = "2026.12.5"\n')
        self.git("tag", "-a", f"release-request-v{VERSION}", "-m", "Request")
        self.git("switch", "-c", "prepare")
        self.commit("pyproject.toml", f'[project]\nversion = "{VERSION}"\n')

    def commit(self, name: str, content: str) -> None:
        (self.root / name).write_text(content, encoding="utf-8")
        self.git("add", "--", name)
        self.git("commit", "-m", name)

    def approve(self) -> None:
        self.git("tag", "-a", f"release-candidate-v{VERSION}", "-m", "Reviewed")
        self.git("switch", "main")
        self.commit("later.rs", "later change")
        self.git("merge", "--no-ff", "prepare", "-m", "Merge release")
        self.git("switch", "prepare")

    def test_main_can_move_but_neither_package_can_follow_it(self) -> None:
        self.approve()
        verify_snapshot(self.root, VERSION, "main")
        self.git("switch", "main")
        with self.assertRaisesRegex(ValueError, "candidate"):
            verify_snapshot(self.root, VERSION, "main")

    def test_reject_even_a_documentation_merge_during_preparation(self) -> None:
        self.git("switch", "main")
        self.commit("README.md", "late change")
        self.git("switch", "prepare")
        self.git("merge", "main", "-m", "Pull newer main")
        self.approve()
        with self.assertRaisesRegex(ValueError, "merge"):
            verify_snapshot(self.root, VERSION, "main")

    def test_reject_cherry_picked_source_or_dependency_changes(self) -> None:
        for name in ("kernel.rs", "pyproject.toml"):
            with self.subTest(name=name):
                self.commit(
                    name, f'[project]\nversion = "{VERSION}"\ndependencies = ["new"]\n'
                )
                self.git(
                    "tag", "-a", f"release-candidate-v{VERSION}", "-m", "Candidate"
                )
                with self.assertRaisesRegex(ValueError, name):
                    verify_snapshot(self.root, VERSION, "HEAD")
                self.git("tag", "-d", f"release-candidate-v{VERSION}")
                self.git("switch", "--detach", "HEAD^")

    def test_unmerged_candidate_is_rejected(self) -> None:
        self.git("tag", "-a", f"release-candidate-v{VERSION}", "-m", "Candidate")
        with self.assertRaisesRegex(ValueError, "main"):
            verify_snapshot(self.root, VERSION, "main")

    def test_lightweight_request_tag_is_rejected(self) -> None:
        self.git("tag", "-f", f"release-request-v{VERSION}", "main")
        self.approve()
        with self.assertRaisesRegex(ValueError, "annotated"):
            verify_snapshot(self.root, VERSION, "main")

    def test_both_workflows_check_the_snapshot_before_building(self) -> None:
        for name in ("release.yml", "release-rust.yml"):
            workflow = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
            self.assertIn("python scripts/verify_release_snapshot.py", workflow)
            self.assertNotIn(
                'test "$(git rev-parse FETCH_HEAD)" = "${GITHUB_SHA}"', workflow
            )
            self.assertIn('git cat-file -t "${GITHUB_REF}"', workflow)
