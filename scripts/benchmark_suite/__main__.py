"""Run ``python -m scripts.benchmark_suite --help`` for benchmark commands."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from scripts.benchmark_suite.catalog import (
    CATALOG_FAMILIES,
    CONNECTOR_FAMILY,
    CONTRACT,
    get_shard,
    shards,
)
from scripts.benchmark_suite.provenance import harness_sha256
from scripts.benchmark_suite.report import build_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    matrix = commands.add_parser("catalog")
    matrix.add_argument("--github-output", type=Path)
    refs = commands.add_parser("refs")
    refs.add_argument("--github-output", type=Path, required=True)
    build = commands.add_parser("build")
    build.add_argument("--source", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    rust = commands.add_parser("build-rust")
    rust.add_argument("--side", choices=("baseline", "candidate"), required=True)
    rust.add_argument("--source", type=Path, required=True)
    rust.add_argument("--output", type=Path, required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("--root", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--shard", required=True)
    run.add_argument("--baseline", type=Path, required=True)
    run.add_argument("--candidate", type=Path, required=True)
    run.add_argument("--baseline-source", type=Path)
    run.add_argument("--prebuilt-rust", action="store_true")
    run.add_argument("--output", type=Path, required=True)
    connectors = commands.add_parser("connectors")
    connectors.add_argument("--baseline-sha", required=True)
    connectors.add_argument("--candidate-sha", required=True)
    connectors.add_argument("--output", type=Path, required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("--input", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    summary.add_argument("--github-summary", type=Path)
    summary.add_argument("--expected-base", required=True)
    summary.add_argument("--expected-head", required=True)
    summary.add_argument("--expected-rust-base", required=True)
    summary.add_argument("--baseline-kind", required=True)
    summary.add_argument("--baseline-ref", required=True)
    return parser.parse_args()


async def run_shard(args: argparse.Namespace) -> int:
    from scripts.benchmark_suite.measure import measure_shard
    from scripts.benchmark_suite.release import load_release

    shard = get_shard(args.shard)
    if shard["family"] == CONNECTOR_FAMILY:
        raise ValueError("use the connectors command with its dedicated services")
    if args.prebuilt_rust and shard["family"] != "rust":
        raise ValueError("only the Rust shard accepts prebuilt benches")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "contract": CONTRACT,
        "harness_sha256": harness_sha256(),
        "shard": shard,
        "cases": [],
        "errors": [],
    }
    try:
        releases = {
            "baseline": load_release(args.baseline),
            "candidate": load_release(args.candidate),
        }
        report["releases"] = releases
        if shard["family"] in CATALOG_FAMILIES:
            report = await measure_shard(shard, releases, output, args.baseline_source)
        else:
            from scripts.benchmark_suite.legacy import measure_legacy

            report = await measure_legacy(
                shard,
                releases,
                output,
                args.baseline_source,
                prebuilt_rust=args.prebuilt_rust,
            )
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    (output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    result = build_report(report["cases"], report["errors"])
    (output / "summary.md").write_text(result.markdown, encoding="utf-8")
    print(result.markdown, end="")
    return int(bool(result.errors))


def main() -> int:
    args = parse_args()
    match args.operation:
        case "catalog":
            matrix = json.dumps({"include": shards()}, separators=(",", ":"))
            print(matrix)
            if args.github_output:
                with args.github_output.open("a", encoding="utf-8") as output:
                    output.write(f"matrix={matrix}\n")
                    non_rust = [shard for shard in shards() if shard["id"] != "rust"]
                    output.write(
                        "non_rust_matrix=" + json.dumps({"include": non_rust}) + "\n"
                    )
        case "build-rust":
            from scripts.benchmark_suite.rust import build_rust_side

            asyncio.run(
                build_rust_side(args.side, args.source.resolve(), args.output.resolve())
            )
        case "build":
            from scripts.benchmark_suite.release import build_release

            asyncio.run(build_release(args.source.resolve(), args.output.resolve()))
        case "refs":
            from scripts.benchmark_suite.refs import write_refs

            write_refs(args.github_output)
        case "worker":
            from scripts.benchmark_suite.worker import main as worker

            worker(args.root)
        case "run" | "connectors":
            runner = {"run": run_shard, "connectors": connector_shard}[args.operation]
            return asyncio.run(runner(args))
        case "summarize":
            from scripts.benchmark_suite.aggregate import summarize

            return summarize(args)
    return 0


async def connector_shard(args: argparse.Namespace) -> int:
    from scripts.benchmark_suite.connectors import run_connectors
    from scripts.toolkit import FULL_SHA

    if not all(
        FULL_SHA.fullmatch(sha) for sha in (args.baseline_sha, args.candidate_sha)
    ):
        raise ValueError("connector reports require full baseline and candidate SHAs")
    shard = get_shard(CONNECTOR_FAMILY)
    report = {
        "contract": CONTRACT,
        "harness_sha256": harness_sha256(),
        "shard": shard,
        "connector_base": args.baseline_sha,
        "connector_head": args.candidate_sha,
        "cases": [],
        "errors": [],
    }
    await run_connectors(shard, report, args.output.resolve())
    result = build_report(report["cases"], report["errors"])
    (args.output / "summary.md").write_text(result.markdown, encoding="utf-8")
    print(result.markdown, end="")
    return int(bool(result.errors))


if __name__ == "__main__":
    raise SystemExit(main())
