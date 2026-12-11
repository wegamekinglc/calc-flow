"""Resolve coverage aliases only to complete, verified same-tree PR measurements."""

from __future__ import annotations

import argparse
import json
import re
import subprocess  # nosec B404 - fixed gh GET command and validated identifiers
import urllib.request
from datetime import datetime
from pathlib import Path

try:
    from scripts.toolkit import FULL_SHA, require_executable, write_json
except ImportError:  # direct execution puts only scripts/ on sys.path
    from toolkit import FULL_SHA, require_executable, write_json

FLAGS = frozenset(("rust", "python"))
# Base commits from before the Studio split still report the retired "studio"
# Coveralls flag; ignore it instead of rejecting those bases.
_RETIRED_FLAGS = frozenset(("studio",))
AGGREGATES = frozenset(("coverage/coveralls", "coverage/coveralls (push)"))
FLAG_PREFIX = "Coveralls - "
COVERAGE = {
    "rust": (
        "Rust combined coverage",
        "Enforce combined Rust and connector line coverage",
        "rust-coverage",
    ),
    "python": (
        "Ruff + unit tests",
        "Run unit, property, and coverage tests",
        "python-coverage",
    ),
}


def _github_pages(endpoint: str) -> list:
    # Absolute gh, fixed read-only GET argv and validated repository/commit IDs.
    completed = subprocess.run(  # noqa: S603  # nosec B603  # nosemgrep
        [
            require_executable("gh"),
            "api",
            "--hostname",
            "github.com",
            "--method",
            "GET",
            "--paginate",
            endpoint,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        shell=False,
    )
    if completed.returncode:
        raise RuntimeError(f"GitHub API {endpoint}: {completed.stderr.strip()}")
    pages, remaining = [], completed.stdout.strip()
    decoder = json.JSONDecoder()
    while remaining:
        page, end = decoder.raw_decode(remaining)
        pages.append(page)
        remaining = remaining[end:].lstrip()
    if not pages:
        raise ValueError(f"GitHub API {endpoint} returned no JSON")
    return pages


def _rows(endpoint: str, key: str | None = None) -> list:
    result = []
    for page in _github_pages(f"{endpoint}?per_page=100"):
        rows = page if key is None else page[key]
        if not isinstance(rows, list):
            raise ValueError(f"GitHub API {endpoint} did not return a list")
        result.extend(rows)
    return result


def _one(items: list, label: str):
    if len(items) != 1:
        raise ValueError(f"expected exactly one {label}, found {len(items)}")
    return items[0]


def _github_object(endpoint: str) -> dict:
    result = _one(_github_pages(endpoint), endpoint)
    if not isinstance(result, dict):
        raise ValueError(f"GitHub API {endpoint} did not return an object")
    return result


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Coveralls JSON redirects are not allowed")


def _coveralls_json(url: str) -> dict:
    if not re.fullmatch(r"https://coveralls\.io/(?:builds|jobs)/[0-9]+\.json", url):
        raise ValueError("untrusted Coveralls JSON URL")
    opener = urllib.request.build_opener(_NoRedirect())
    with opener.open(url, timeout=30) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError("Coveralls JSON did not return an object")
    return result


def _report_location(status: dict, kind: str) -> tuple[str, int]:
    match = re.fullmatch(
        rf"https://coveralls\.io/{kind}/([0-9]+)", status["target_url"]
    )
    if match is None:
        raise ValueError(f"invalid Coveralls {kind} status URL")
    return status["target_url"] + ".json", int(match[1])


def _run_id(repository: str, url: str) -> int:
    match = re.fullmatch(
        rf"https://github\.com/{re.escape(repository)}/actions/runs/([0-9]+)", url
    )
    if match is None:
        raise ValueError("Coveralls build run URL is outside the repository")
    return int(match[1])


def _latest_statuses(repository: str, sha: str) -> dict:
    rows = _rows(f"repos/{repository}/commits/{sha}/statuses")
    latest = {}
    for row in sorted(rows, key=lambda row: row["id"], reverse=True):
        context = row["context"]
        if context in AGGREGATES or context.startswith(FLAG_PREFIX):
            latest.setdefault(context, row)
    return latest


def _flag_statuses(statuses: dict) -> dict:
    flags = {
        context.removeprefix(FLAG_PREFIX): row
        for context, row in statuses.items()
        if context.startswith(FLAG_PREFIX)
    }
    if not flags.keys() <= FLAGS | _RETIRED_FLAGS:
        raise ValueError("unexpected Coveralls flags")
    return {name: row for name, row in flags.items() if name in FLAGS}


def _flag_report(repository: str, status: dict, run_id: int) -> dict:
    url, number = _report_location(status, "jobs")
    report = _coveralls_json(url)
    if report["id"] != number or report["repo_name"] != repository:
        raise ValueError("Coveralls flag report identity differs")
    full_number = report["full_number"]
    if not isinstance(full_number, str) or not re.fullmatch(
        rf"{run_id}\.[0-9]+", full_number
    ):
        raise ValueError("Coveralls flag report belongs to a different build run")
    return {"status": status, "report": report}


def _coverage_report(repository: str, statuses: dict) -> dict:
    flags = _flag_statuses(statuses)
    aggregate = _one(
        [row for name, row in statuses.items() if name in AGGREGATES],
        "Coveralls aggregate",
    )
    url, number = _report_location(aggregate, "builds")
    build = _coveralls_json(url)
    if build["id"] != number or build["repo_name"] != repository:
        raise ValueError("Coveralls build identity differs")
    run_id = _run_id(repository, build["url"])
    return {
        "aggregate": aggregate,
        "build": build,
        "run_id": run_id,
        "flags": {
            name: _flag_report(repository, status, run_id)
            for name, status in flags.items()
        },
    }


def _require_successful_statuses(statuses: dict) -> None:
    if any(row["state"] != "success" for row in statuses.values()):
        raise ValueError("all existing Coveralls statuses must be successful")


def _tree(repository: str, sha: str) -> str:
    if not FULL_SHA.fullmatch(sha):
        raise ValueError("measurement or head SHA is not a full commit SHA")
    commit = _github_object(f"repos/{repository}/git/commits/{sha}")
    if commit["sha"] != sha:
        raise ValueError("GitHub commit identity differs")
    tree = commit["tree"]["sha"]
    if not FULL_SHA.fullmatch(tree):
        raise ValueError("GitHub full tree identity is missing")
    return tree


def _merged_pull(repository: str, base_sha: str) -> dict:
    associated = _rows(f"repos/{repository}/commits/{base_sha}/pulls")
    candidate = _one(
        [pr for pr in associated if pr["merge_commit_sha"] == base_sha],
        "merged PR for the base commit",
    )
    number = candidate["number"]
    if type(number) is not int or number <= 0:
        raise ValueError("invalid merged PR number")
    pull = _github_object(f"repos/{repository}/pulls/{number}")
    _check_merged_pull(pull, repository, base_sha, number)
    return pull


def _check_merged_pull(pull: dict, repository: str, base_sha: str, number: int) -> None:
    expected = {
        "number": number,
        "merge_commit_sha": base_sha,
        "merged": True,
        "state": "closed",
    }
    if (
        any(pull.get(key) != value for key, value in expected.items())
        or not pull["merged_at"]
    ):
        raise ValueError("associated PR is not the actual merged base PR")
    for side in ("head", "base"):
        if pull[side]["repo"]["full_name"] != repository:
            raise ValueError("merged PR belongs to a different repository")


def _successful_run(
    repository: str, head_sha: str, repository_id: int, report: dict
) -> dict:
    run = _github_object(f"repos/{repository}/actions/runs/{report['run_id']}")
    expected = {
        "id": report["run_id"],
        "head_sha": head_sha,
        "event": "pull_request",
        "path": ".github/workflows/ci-linux.yml",
        "status": "completed",
        "conclusion": "success",
        "html_url": report["build"]["url"],
    }
    if any(run.get(key) != value for key, value in expected.items()):
        raise ValueError("candidate is not a successful Linux CI run")
    if type(run.get("run_attempt")) is not int or run["run_attempt"] < 1:
        raise ValueError("candidate Linux CI run has an invalid attempt number")
    for key in ("repository", "head_repository"):
        if run[key]["full_name"] != repository or run[key]["id"] != repository_id:
            raise ValueError("Linux run repository differs")
    return run


def _check_coverage_job(job: dict, run: dict, step_name: str) -> None:
    expected = {
        "run_id": run["id"],
        "run_attempt": run["run_attempt"],
        "head_sha": run["head_sha"],
        "status": "completed",
        "conclusion": "success",
    }
    if any(job.get(key) != value for key, value in expected.items()):
        raise ValueError("coverage job did not succeed for this run/attempt/head")
    step = _one(
        [step for step in job["steps"] if step["name"] == step_name],
        "required coverage step",
    )
    if step["status"] != "completed" or step["conclusion"] != "success":
        raise ValueError("required coverage step did not succeed")


def _coverage_jobs(repository: str, run: dict) -> dict:
    jobs = _rows(
        f"repos/{repository}/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs",
        "jobs",
    )
    result = {}
    for flag, (name, step, _) in COVERAGE.items():
        job = _one([job for job in jobs if job["name"] == name], f"{flag} coverage job")
        _check_coverage_job(job, run, step)
        result[flag] = job
    return result


def _utc_time(value: object) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("coverage artifact or job has an invalid UTC timestamp")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(
            "coverage artifact or job has an invalid UTC timestamp"
        ) from error


def _check_artifact_content(artifact: dict) -> None:
    if artifact["expired"] is not False or not re.fullmatch(
        r"sha256:[0-9a-f]{64}", artifact.get("digest") or ""
    ):
        raise ValueError("coverage artifact is expired or has no SHA256 digest")
    if type(artifact["size_in_bytes"]) is not int or artifact["size_in_bytes"] <= 0:
        raise ValueError("coverage artifact is empty")


def _check_artifact(artifact: dict, run: dict, job: dict) -> None:
    _check_artifact_content(artifact)
    expected = {
        "id": run["id"],
        "head_sha": run["head_sha"],
        "repository_id": run["repository"]["id"],
        "head_repository_id": run["head_repository"]["id"],
    }
    if any(
        artifact["workflow_run"].get(key) != value for key, value in expected.items()
    ):
        raise ValueError("coverage artifact belongs to another run/head/repository")
    created = _utc_time(artifact.get("created_at"))
    started = _utc_time(job.get("started_at"))
    completed = _utc_time(job.get("completed_at"))
    if not started <= created <= completed:
        raise ValueError("coverage artifact was not created during its successful job")


def _coverage_artifacts(repository: str, run: dict, jobs: dict) -> dict:
    artifacts = _rows(
        f"repos/{repository}/actions/runs/{run['id']}/artifacts", "artifacts"
    )
    result = {}
    for flag, (_, _, name) in COVERAGE.items():
        artifact = _one(
            [item for item in artifacts if item["name"] == name],
            f"{flag} coverage artifact",
        )
        _check_artifact(artifact, run, jobs[flag])
        result[flag] = artifact
    return result


def _equivalent_candidate(repository: str, base_sha: str, tree: str) -> dict | None:
    pull = _merged_pull(repository, base_sha)
    head = pull["head"]["sha"]
    if _tree(repository, head) != tree:
        return None
    statuses = _latest_statuses(repository, head)
    if _flag_statuses(statuses).keys() != FLAGS:
        raise ValueError("candidate measurement must contain both flags")
    _require_successful_statuses(statuses)
    report = _coverage_report(repository, statuses)
    measurement = report["build"]["commit_sha"]
    if _tree(repository, measurement) != tree:
        raise ValueError("actual measurement full tree differs from the base")
    run = _successful_run(repository, head, pull["base"]["repo"]["id"], report)
    jobs = _coverage_jobs(repository, run)
    return {
        "pull_request": pull,
        "head_sha": head,
        "head_tree": tree,
        "measurement_sha": measurement,
        "measurement_tree": tree,
        "report": report,
        "run": run,
        "jobs": jobs,
        "artifacts": _coverage_artifacts(repository, run, jobs),
    }


def _complete_head_candidate(repository: str, base_sha: str, report: dict) -> dict:
    tree = _tree(repository, base_sha)
    measurement = report["build"]["commit_sha"]
    if _tree(repository, measurement) != tree:
        raise ValueError("actual measurement full tree differs from the base")
    repo = _github_object(f"repos/{repository}")
    if (
        repo["full_name"] != repository
        or type(repo["id"]) is not int
        or repo["id"] <= 0
    ):
        raise ValueError("requested repository identity differs")
    run = _successful_run(repository, base_sha, repo["id"], report)
    jobs = _coverage_jobs(repository, run)
    return {
        "head_sha": base_sha,
        "head_tree": tree,
        "measurement_sha": measurement,
        "measurement_tree": tree,
        "report": report,
        "run": run,
        "jobs": jobs,
        "artifacts": _coverage_artifacts(repository, run, jobs),
    }


def _resolve_head_measurement(
    repository: str, base_sha: str, result: dict, report: dict
) -> dict:
    if _flag_statuses(result["base_statuses"]).keys() != FLAGS:
        raise ValueError("base Coveralls build measured a different commit")
    _require_successful_statuses(result["base_statuses"])
    candidate = _complete_head_candidate(repository, base_sha, report)
    return {
        **result,
        "origin": "same_tree_pull_request",
        "source_tree": candidate["head_tree"],
        "base_report": report,
        "candidate": candidate,
        "compare_sha": candidate["measurement_sha"],
    }


def _validate_request(repository: str, base_sha: str) -> None:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository, flags=re.ASCII):
        raise ValueError("repository must be owner/repo")
    if not FULL_SHA.fullmatch(base_sha):
        raise ValueError("base SHA must be a full hexadecimal commit SHA")


def resolve(repository: str, base_sha: str) -> dict:
    _validate_request(repository, base_sha)
    result = {
        "repository": repository,
        "base_sha": base_sha,
        "compare_sha": "",
    }
    if base_sha == "0" * 40:
        return {**result, "origin": "default_new_branch", "base_statuses": {}}
    statuses = _latest_statuses(repository, base_sha)
    flags = _flag_statuses(statuses)
    result = {**result, "base_statuses": statuses}
    if not flags:
        if statuses:
            raise ValueError("Coveralls aggregate exists without any flag reports")
        return {**result, "origin": "default_no_flags"}
    if flags.keys() != FLAGS:
        _require_successful_statuses(statuses)
    # A cancelled push can publish a flag before its aggregate is available.
    # With only partial flags, look for a verified equivalent PR measurement.
    if flags.keys() == FLAGS or statuses.keys() & AGGREGATES:
        report = _coverage_report(repository, statuses)
        if report["build"]["commit_sha"] != base_sha:
            return _resolve_head_measurement(repository, base_sha, result, report)
        result["base_report"] = report
        if flags.keys() == FLAGS:
            return {**result, "origin": "default_complete_flags"}
    tree = _tree(repository, base_sha)
    candidate = _equivalent_candidate(repository, base_sha, tree)
    if candidate is None:
        return {
            **result,
            "origin": "default_incompatible_merge_tree",
            "source_tree": tree,
        }
    return {
        **result,
        "origin": "equivalent_merged_pr",
        "source_tree": tree,
        "candidate": candidate,
        "compare_sha": candidate["measurement_sha"],
    }


def _record_failure(args, error: Exception) -> None:
    record = {
        "repository": args.repository,
        "base_sha": args.base_sha,
        "origin": "resolution_error",
        "error": f"{type(error).__name__}: {error}",
        "request_url": getattr(error, "url", None),
    }
    try:
        write_json(args.provenance, record, exclusive=True)
    except OSError as save_error:
        error.add_note(f"Could not save failure provenance: {save_error}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--github-output", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = resolve(args.repository, args.base_sha)
    except Exception as error:
        _record_failure(args, error)
        raise
    write_json(args.provenance, result, exclusive=True)
    with args.github_output.open("a") as stream:
        stream.write(f"compare_sha={result['compare_sha']}\n")
    print(
        json.dumps({key: result[key] for key in ("origin", "base_sha", "compare_sha")})
    )


if __name__ == "__main__":
    main()
