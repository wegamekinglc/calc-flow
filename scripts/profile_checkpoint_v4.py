"""P3.7 checkpoint-on/off evidence drivers."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    from scripts.profile_warm_stream import (
        _native_binary_identity,
        _settle_native_process,
        _verify_native_binaries,
        paired_summary,
    )
    from scripts.toolkit import command_output, sha256_file
except ImportError:  # direct execution puts only scripts/ on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.profile_warm_stream import (
        _native_binary_identity,
        _settle_native_process,
        _verify_native_binaries,
        paired_summary,
    )
    from scripts.toolkit import command_output, sha256_file

DIRECT_TEST = (
    "runtime::streaming::operator_task::performance_evidence::"
    "checkpoint_direct_evidence"
)
DIRECT_CONTRACT = "calc-flow.checkpoint-v4-direct/1"
DIRECT_CASES = ("1x1-dual", "6400x64-dual")
RUNNER_TEST = (
    "runtime::streaming::operator_task::performance_evidence::"
    "checkpoint_runner_evidence"
)
RUNNER_CONTRACT = "calc-flow.checkpoint-v4-runner/2"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def paired_statistics(rounds: list[dict[str, Any]], gate: float) -> dict[str, Any]:
    per_round = []
    all_on = []
    all_off = []
    for index, evidence in enumerate(rounds, 1):
        pairs = evidence["pairs"]
        on = [sample["on_median_seconds"] for sample in pairs]
        off = [sample["off_median_seconds"] for sample in pairs]
        all_on.extend(on)
        all_off.extend(off)
        summary = paired_summary(on, off, rows=len(pairs))
        per_round.append(
            {
                "round": index,
                "on_off_median": summary["paired_speedup_median"] - 1,
                "on_off_ci95": [
                    boundary - 1 for boundary in summary["paired_speedup_ci95"]
                ],
                "summary": summary,
            }
        )
    pooled = paired_summary(all_on, all_off, rows=len(all_on))
    pooled_median = pooled["paired_speedup_median"] - 1
    intervals = [item["on_off_ci95"] for item in per_round]
    if (
        any(lower > gate for lower, _ in intervals)
        or pooled_median > gate
        and all(lower > gate for lower, _ in intervals)
    ):
        verdict = "failed"
    elif any(lower <= gate <= upper for lower, upper in intervals):
        verdict = "inconclusive"
    elif pooled_median > gate:
        verdict = "failed"
    else:
        verdict = "passed"
    return {
        "gate": gate,
        "metric": "median(on_median_30 / off_median_30 - 1)",
        "per_round": per_round,
        "pooled": {
            "on_off_median": pooled_median,
            "on_off_ci95": [boundary - 1 for boundary in pooled["paired_speedup_ci95"]],
            "summary": pooled,
        },
        "verdict": verdict,
    }


def _runner_rate_summary(summary: dict[str, Any]) -> dict[str, Any]:
    # paired_summary also describes its inputs as duration samples. In M3/M4
    # the samples are already throughputs, so expose the percentiles as rates.
    return {
        "throughput_rows_per_second": {
            mode: {
                "p50": summary[arm]["p50_seconds"],
                "p95": summary[arm]["p95_seconds"],
                "cv": summary[arm]["cv"],
            }
            for mode, arm in (("on", "baseline"), ("off", "candidate"))
        },
        "bootstrap_resamples": summary["bootstrap_resamples"],
    }


def paired_runner_statistics(
    rounds: list[dict[str, Any]], gate: float
) -> dict[str, Any]:
    per_round = []
    all_on = []
    all_off = []
    for index, evidence in enumerate(rounds, 1):
        on = [pair["on"]["rows_per_second"] for pair in evidence["pairs"]]
        off = [pair["off"]["rows_per_second"] for pair in evidence["pairs"]]
        all_on.extend(on)
        all_off.extend(off)
        summary = paired_summary(on, off, rows=len(on))
        per_round.append(
            {
                "round": index,
                "on_off_median": summary["paired_speedup_median"],
                "on_off_ci95": summary["paired_speedup_ci95"],
                "summary": _runner_rate_summary(summary),
            }
        )
    pooled = paired_summary(all_on, all_off, rows=len(all_on))
    pooled_median = pooled["paired_speedup_median"]
    intervals = [item["on_off_ci95"] for item in per_round]
    if (
        any(upper < gate for _, upper in intervals)
        or pooled_median < gate
        and all(upper < gate for _, upper in intervals)
    ):
        verdict = "failed"
    elif any(lower <= gate <= upper for lower, upper in intervals):
        verdict = "inconclusive"
    elif pooled_median < gate:
        verdict = "failed"
    else:
        verdict = "passed"
    return {
        "gate": gate,
        "metric": "median(on_rows_s / off_rows_s)",
        "per_round": per_round,
        "pooled": {
            "on_off_median": pooled_median,
            "on_off_ci95": pooled["paired_speedup_ci95"],
            "summary": _runner_rate_summary(pooled),
        },
        "verdict": verdict,
    }


def _validate_runner_arm(
    value: dict[str, Any], args: argparse.Namespace, *, enabled: bool
) -> None:
    if value.get("checkpointing") is not enabled:
        raise ValueError("runner arm mode is inconsistent")
    if (value.get("seconds"), value.get("checkpoint_interval_ms")) != (
        args.seconds,
        args.checkpoint_ms,
    ):
        raise ValueError("runner arm timing differs from its request")
    rows = value.get("sink_rows_at_cutoff")
    if type(rows) is not int or rows <= 0:
        raise ValueError("runner arm has no delivered rows at cutoff")
    if value.get("rows_per_second") != rows / args.seconds:
        raise ValueError("runner arm has invalid throughput")
    _validate_runner_cleanup(value, enabled=enabled)
    _validate_runner_checkpoint(value, args, enabled=enabled)


def _validate_runner_cleanup(value: dict[str, Any], *, enabled: bool) -> None:
    if value.get("cleanup_completed") is not True:
        raise ValueError("runner arm cleanup failed")
    objects = value.get("checkpoint_objects")
    if type(objects) is not int or objects < 0 or (objects > 0) is not enabled:
        raise ValueError("runner arm checkpoint objects disagree with its mode")


def _runner_nonterminal_frontier(status: dict[str, Any]) -> object:
    checkpoint = status.get("checkpoint", {})
    sources = status.get("sources", {})
    if checkpoint.get("terminal") is not False or len(sources) != 1:
        raise ValueError("runner cutoff requires a nonterminal job with one source")
    if next(iter(sources.values())).get("ended") is not False:
        raise ValueError("runner source ended before cutoff")
    if "last_completed_epoch" not in checkpoint:
        raise ValueError("runner cutoff lacks a completed frontier observation")
    return checkpoint["last_completed_epoch"]


def _validate_retained_runner_suffix(retained: object, frontier: int) -> None:
    if not isinstance(retained, list) or not retained:
        raise ValueError("runner cutoff proof lacks a retained suffix")
    start = frontier - len(retained) + 1
    if start < 1:
        raise ValueError("runner retained suffix starts before the first epoch")
    for epoch, expected in zip(retained, range(start, frontier + 1), strict=True):
        if type(epoch) is not int or epoch != expected:
            raise ValueError(
                "runner retained suffix disagrees with the cutoff frontier"
            )


def _validate_runner_checkpoint(
    value: dict[str, Any], args: argparse.Namespace, *, enabled: bool
) -> None:
    frontier = _runner_nonterminal_frontier(value.get("status_at_cutoff", {}))
    completed = value.get("completed_nonterminal_epochs")
    retained = value.get("retained_nonterminal_epochs")
    if type(completed) is not int:
        raise ValueError("runner checkpoint coverage must be an integer")
    if not enabled:
        if (completed, retained, frontier) != (0, [], None):
            raise ValueError("checkpoint-off arm reported a completed epoch at cutoff")
        return
    if type(frontier) is not int or not args.minimum_epochs <= frontier < 1 << 64:
        raise ValueError("runner checkpoint coverage is invalid or insufficient")
    if completed != frontier:
        raise ValueError(
            "runner checkpoint coverage disagrees with the cutoff frontier"
        )
    _validate_retained_runner_suffix(retained, frontier)


def _validate_runner_warmups(
    warmups: list[dict[str, Any]], args: argparse.Namespace
) -> None:
    if len(warmups) != 2:
        raise ValueError("runner warmup modes differ from its request")
    for group, enabled in zip(warmups, (True, False), strict=True):
        arms = group.get("arms", [])
        if (
            group.get("checkpointing") is not enabled
            or len(arms) != args.warmups_per_arm_round
        ):
            raise ValueError("runner warmup count or mode differs from its request")
        for arm in arms:
            _validate_runner_arm(arm, args, enabled=enabled)


def _validate_runner_round(
    value: dict[str, Any], args: argparse.Namespace, number: int
) -> None:
    if value.get("round") != number:
        raise ValueError("runner evidence round order differs from its request")
    _validate_runner_warmups(value.get("warmups", []), args)
    pairs = value.get("pairs", [])
    if len(pairs) != args.pairs:
        raise ValueError("runner pair count differs from its request")
    for index, pair in enumerate(pairs):
        order = "AB" if index % 2 == 0 else "BA"
        if pair.get("pair") != index or pair.get("order") != order:
            raise ValueError("runner pair order differs from its request")
        _validate_runner_arm(pair.get("on", {}), args, enabled=True)
        _validate_runner_arm(pair.get("off", {}), args, enabled=False)


def _validate_runner_provenance(
    evidence: dict[str, Any], args: argparse.Namespace, state_root: Path
) -> None:
    executable = evidence.get("executable")
    if evidence.get("debug_assertions") is not False or (
        not isinstance(executable, str)
        or Path(executable).resolve() != args.binary.resolve()
    ):
        raise ValueError("runner evidence did not use the requested release binary")
    observed_root = evidence.get("state_root")
    if (
        not isinstance(observed_root, str)
        or Path(observed_root).resolve() != state_root
    ):
        raise ValueError("runner evidence did not use the requested state filesystem")


def validate_runner_evidence(
    evidence: dict[str, Any], args: argparse.Namespace, state_root: Path
) -> None:
    if evidence.get("contract") != RUNNER_CONTRACT:
        raise ValueError("unexpected runner evidence contract")
    _validate_runner_provenance(evidence, args, state_root)
    if evidence.get("checkpoint_interval_ms") != args.checkpoint_ms:
        raise ValueError("runner checkpoint interval differs from its request")
    if evidence.get("seconds") != args.seconds:
        raise ValueError("runner measurement duration differs from its request")
    if (
        evidence.get("entities") != args.entities
        or evidence.get("batch_rows") != args.batch_rows
    ):
        raise ValueError("runner workload differs from its request")
    rounds = evidence.get("rounds", [])
    if len(rounds) != args.rounds:
        raise ValueError("runner round count differs from its request")
    for number, value in enumerate(rounds, 1):
        _validate_runner_round(value, args, number)


def _validate_direct_pair(pair: dict[str, Any], args: argparse.Namespace) -> None:
    if pair.get("dispatches_per_arm") != args.dispatches:
        raise ValueError("direct evidence dispatch count differs from its request")
    for name in ("on_median_seconds", "off_median_seconds"):
        value = pair.get(name)
        if not isinstance(value, float) or value <= 0:
            raise ValueError(f"direct evidence contains an invalid {name}")
    if pair.get("output_digest") is None:
        raise ValueError("direct evidence lacks an output digest")


def validate_direct_evidence(
    evidence: dict[str, Any], args: argparse.Namespace
) -> None:
    if evidence.get("contract") != DIRECT_CONTRACT:
        raise ValueError("unexpected direct evidence contract")
    if evidence.get("case") != args.case:
        raise ValueError("direct evidence case differs from its request")
    if evidence.get("history_rows") != args.history_rows:
        raise ValueError("direct evidence history differs from its request")
    if evidence.get("recorder") != args.recorder:
        raise ValueError("direct evidence recorder differs from its request")
    pairs = evidence.get("pairs", [])
    if len(pairs) != args.pairs:
        raise ValueError("direct evidence pair count differs from its request")
    for pair in pairs:
        _validate_direct_pair(pair, args)


async def run_direct_round(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite direct evidence: {output}")
    environment = dict(
        os.environ,
        CALC_FLOW_CHECKPOINT_V4_DIRECT_OUTPUT=str(output),
        CALC_FLOW_CHECKPOINT_V4_DIRECT_CASE=args.case,
        CALC_FLOW_CHECKPOINT_V4_DIRECT_HISTORY=str(args.history_rows),
        CALC_FLOW_CHECKPOINT_V4_DIRECT_RECORDER=args.recorder,
        CALC_FLOW_CHECKPOINT_V4_DIRECT_PAIRS=str(args.pairs),
        CALC_FLOW_CHECKPOINT_V4_DIRECT_DISPATCHES=str(args.dispatches),
    )
    with output.with_suffix(".log").open("wb") as log:
        creation = asyncio.create_task(
            asyncio.create_subprocess_exec(
                str(args.binary),
                "--exact",
                DIRECT_TEST,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
                env=environment,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
            )
        )
        process = None
        try:
            process = await asyncio.shield(creation)
            code = await process.wait()
        except BaseException as error:
            await _settle_native_process(creation, process, error)
            raise
    if code:
        raise RuntimeError(
            f"direct evidence binary exited {code}; see {output.with_suffix('.log')}"
        )
    evidence = json.loads(output.read_text(encoding="utf-8"))
    validate_direct_evidence(evidence, args)
    return evidence


async def run_runner_case(
    args: argparse.Namespace, output: Path, state_root: Path
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite runner evidence: {output}")
    environment = dict(
        os.environ,
        CALC_FLOW_CHECKPOINT_V4_RUNNER_OUTPUT=str(output),
        CALC_FLOW_CHECKPOINT_V4_RUNNER_ENTITIES=str(args.entities),
        CALC_FLOW_CHECKPOINT_V4_RUNNER_BATCH_ROWS=str(args.batch_rows),
        CALC_FLOW_CHECKPOINT_V4_RUNNER_CHECKPOINT_MS=str(args.checkpoint_ms),
        CALC_FLOW_CHECKPOINT_V4_RUNNER_ROUNDS=str(args.rounds),
        CALC_FLOW_CHECKPOINT_V4_RUNNER_PAIRS=str(args.pairs),
        CALC_FLOW_CHECKPOINT_V4_RUNNER_SECONDS=str(args.seconds),
        CALC_FLOW_CHECKPOINT_V4_RUNNER_WARMUPS=str(args.warmups_per_arm_round),
        CALC_FLOW_CHECKPOINT_V4_RUNNER_MIN_EPOCHS=str(args.minimum_epochs),
        TMPDIR=str(state_root),
        TEMP=str(state_root),
        TMP=str(state_root),
    )
    with output.with_suffix(".log").open("xb") as log:
        creation = asyncio.create_task(
            asyncio.create_subprocess_exec(
                str(args.binary),
                "--exact",
                RUNNER_TEST,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
                env=environment,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
            )
        )
        process = None
        try:
            process = await asyncio.shield(creation)
            code = await process.wait()
        except BaseException as error:
            await _settle_native_process(creation, process, error)
            raise
    if code:
        raise RuntimeError(
            f"runner evidence binary exited {code}; see {output.with_suffix('.log')}"
        )
    evidence = json.loads(output.read_text(encoding="utf-8"))
    validate_runner_evidence(evidence, args, state_root)
    return evidence


def _linux_filesystem_type(device: int) -> str | None:
    if sys.platform != "linux":
        return None
    try:
        mounts = Path("/proc/self/mountinfo").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return None
    device_number = f"{os.major(device)}:{os.minor(device)}"
    for line in mounts.splitlines():
        mount, _, filesystem = line.partition(" - ")
        if mount.split()[2] == device_number:
            return filesystem.split()[0]
    return None


def _runner_provenance(work: Path) -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[1]
    device = work.stat().st_dev
    return {
        "checkout_revision": command_output(
            ("git", "rev-parse", "HEAD"), cwd=repository, timeout=2
        ),
        "cargo_lock_sha256": sha256_file(repository / "Cargo.lock"),
        "platform": platform.system(),
        "kernel_release": platform.release(),
        "architecture": platform.machine(),
        "state_filesystem": {
            "directory": str(work),
            "device": device,
            "type": _linux_filesystem_type(device),
        },
    }


def runner_markdown(report: dict[str, Any]) -> str:
    statistics = report["statistics"]
    lines = [
        f"# Checkpoint v4 runner {report['configuration']['checkpoint_ms']} ms",
        "",
        f"Verdict: **{statistics['verdict']}**; "
        f"gate: on/off >= {statistics['gate']:.2f}.",
        "",
        "| Round | On/off median | 95% interval |",
        "|-------|--------------:|--------------|",
    ]
    for item in statistics["per_round"]:
        low, high = item["on_off_ci95"]
        lines.append(
            f"| {item['round']} | {item['on_off_median']:.2%} | "
            f"[{low:.2%}, {high:.2%}] |"
        )
    pooled = statistics["pooled"]
    lines.extend(
        [
            f"| Pooled | {pooled['on_off_median']:.2%} | "
            f"[{pooled['on_off_ci95'][0]:.2%}, {pooled['on_off_ci95'][1]:.2%}] |",
            "",
            f"Wall time: {report['wall_seconds']:.3f} seconds within budget: "
            f"{report['within_budget']}. Binary: `{report['binary']['sha256']}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _prepare_runner_artifacts(
    work: Path, output: Path
) -> tuple[Path, Path, Path, Path]:
    if work.exists() and any(work.iterdir()):
        raise FileExistsError(f"runner work directory is not empty: {work}")
    output = output.absolute()
    markdown = output.with_suffix(".md")
    path = work / "runner.json"
    log = path.with_suffix(".log")
    artifacts = (output, markdown, path, log)
    if len({artifact.resolve() for artifact in artifacts}) != len(artifacts):
        raise ValueError("runner evidence artifacts need distinct paths")
    for report_path in (output, markdown):
        if report_path.exists() or report_path.is_symlink():
            raise FileExistsError(f"refusing to overwrite runner report: {report_path}")
    work.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output, markdown, path, log


async def runner(args: argparse.Namespace) -> None:
    started = time.monotonic()
    binary = _native_binary_identity(args.binary, "checkpoint-v4-runner")
    work = args.work_dir.resolve()
    output, markdown, path, log = _prepare_runner_artifacts(work, args.output)
    provenance = _runner_provenance(work)
    evidence = None
    error = None
    try:
        with tempfile.TemporaryDirectory(dir=work, prefix="state-") as directory:
            remaining = args.budget_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("runner acquisition exceeded its wall-clock budget")
            deadline = asyncio.timeout(remaining)
            try:
                async with deadline:
                    evidence = await run_runner_case(
                        args, path, Path(directory).resolve()
                    )
            except TimeoutError as exc:
                if not deadline.expired():
                    raise
                raise TimeoutError(
                    "runner acquisition exceeded its wall-clock budget"
                ) from exc
        _verify_native_binaries([binary])
    except Exception as exc:
        error = str(exc)
    raw = {"path": str(path), "sha256": sha256_file(path)} if path.is_file() else None
    configuration = {
        "entities": args.entities,
        "batch_rows": args.batch_rows,
        "checkpoint_ms": args.checkpoint_ms,
        "rounds": args.rounds,
        "pairs": args.pairs,
        "seconds": args.seconds,
        "warmups_per_arm_round": args.warmups_per_arm_round,
        "minimum_epochs": args.minimum_epochs,
        "budget_seconds": args.budget_seconds,
    }
    statistics = (
        paired_runner_statistics(
            evidence["rounds"], 0.75 if args.checkpoint_ms == 100 else 0.90
        )
        if evidence is not None and error is None
        else None
    )
    elapsed = time.monotonic() - started
    if elapsed > args.budget_seconds and error is None:
        error = "runner acquisition exceeded its wall-clock budget"
        statistics = None
    report = {
        "schema": "calc-flow.checkpoint-v4-runner-report.v2",
        "configuration": configuration,
        "binary": binary,
        "provenance": provenance,
        "raw_evidence": raw,
        "log": str(log) if log.is_file() else None,
        "statistics": statistics,
        "wall_seconds": elapsed,
        "within_budget": elapsed <= args.budget_seconds,
        "error": error,
    }
    with output.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(report, indent=2) + "\n")
    if statistics is not None:
        with markdown.open("x", encoding="utf-8") as destination:
            destination.write(runner_markdown(report))
    print(json.dumps(report, indent=2))
    if error is not None:
        raise RuntimeError(error)
    if statistics["verdict"] != "passed":
        raise SystemExit(2)


def direct_markdown(report: dict[str, Any]) -> str:
    statistics = report["statistics"]
    lines = [
        f"# Checkpoint v4 direct {report['configuration']['case']}",
        "",
        f"Verdict: **{statistics['verdict']}**; "
        f"gate: on/off - 1 <= {statistics['gate']:.3f}.",
        "",
        "| Round | On/off median | 95% interval |",
        "|-------|--------------:|--------------|",
    ]
    for item in statistics["per_round"]:
        low, high = item["on_off_ci95"]
        lines.append(
            f"| {item['round']} | {item['on_off_median']:.4%} | "
            f"[{low:.4%}, {high:.4%}] |"
        )
    pooled = statistics["pooled"]
    lines.extend(
        [
            f"| Pooled | {pooled['on_off_median']:.4%} | "
            f"[{pooled['on_off_ci95'][0]:.4%}, {pooled['on_off_ci95'][1]:.4%}] |",
            "",
            f"Wall time: {report['wall_seconds']:.3f} seconds within budget: "
            f"{report['within_budget']}. Binary: `{report['binary']['sha256']}`.",
            "",
        ]
    )
    return "\n".join(lines)


async def direct(args: argparse.Namespace) -> None:
    started = time.monotonic()
    binary = _native_binary_identity(args.binary, "checkpoint-v4")
    work = args.work_dir.resolve()
    if work.exists() and any(work.iterdir()):
        raise FileExistsError(f"direct work directory is not empty: {work}")
    work.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite direct report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    rounds = []
    raw = []
    error = None
    try:
        for number in range(1, args.rounds + 1):
            path = work / f"round-{number}.json"
            evidence = await run_direct_round(args, path)
            rounds.append(evidence)
            raw.append({"path": str(path), "sha256": sha256_file(path)})
    except BaseException as exc:
        error = repr(exc)
    _verify_native_binaries([binary])
    elapsed = time.monotonic() - started
    configuration = {
        "case": args.case,
        "history_rows": args.history_rows,
        "recorder": args.recorder,
        "rounds": args.rounds,
        "pairs": args.pairs,
        "dispatches": args.dispatches,
        "budget_seconds": args.budget_seconds,
    }
    statistics = paired_statistics(rounds, 0.03) if rounds else None
    report = {
        "schema": "calc-flow.checkpoint-v4-direct-report.v1",
        "configuration": configuration,
        "binary": binary,
        "raw_rounds": raw,
        "statistics": statistics,
        "wall_seconds": elapsed,
        "within_budget": elapsed <= args.budget_seconds,
        "error": error,
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if statistics is not None:
        output.with_suffix(".md").write_text(direct_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if error is not None:
        raise RuntimeError(error)
    if elapsed > args.budget_seconds:
        raise RuntimeError("direct acquisition exceeded its budget")
    if statistics["verdict"] != "passed":
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    direct_parser = commands.add_parser("direct")
    direct_parser.add_argument("--binary", type=Path, required=True)
    direct_parser.add_argument("--case", choices=DIRECT_CASES, required=True)
    direct_parser.add_argument("--history-rows", type=positive_int, required=True)
    direct_parser.add_argument("--recorder", choices=("absent",), default="absent")
    direct_parser.add_argument("--rounds", type=positive_int, default=2)
    direct_parser.add_argument("--pairs", type=positive_int, default=10)
    direct_parser.add_argument("--dispatches", type=positive_int, default=30)
    direct_parser.add_argument("--budget-seconds", type=positive_float, required=True)
    direct_parser.add_argument("--work-dir", type=Path, required=True)
    direct_parser.add_argument("--output", type=Path, required=True)
    direct_parser.set_defaults(handler=direct)
    runner_parser = commands.add_parser("runner")
    runner_parser.add_argument("--binary", type=Path, required=True)
    runner_parser.add_argument("--entities", type=positive_int, default=64)
    runner_parser.add_argument("--batch-rows", type=positive_int, default=6400)
    runner_parser.add_argument("--checkpoint-ms", type=positive_int, required=True)
    runner_parser.add_argument("--rounds", type=positive_int, default=2)
    runner_parser.add_argument("--pairs", type=positive_int, default=10)
    runner_parser.add_argument("--seconds", type=positive_int, default=5)
    runner_parser.add_argument("--warmups-per-arm-round", type=positive_int, default=1)
    runner_parser.add_argument(
        "--minimum-completed-nonterminal-epochs",
        dest="minimum_epochs",
        type=positive_int,
        required=True,
    )
    runner_parser.add_argument("--budget-seconds", type=positive_float, required=True)
    runner_parser.add_argument("--work-dir", type=Path, required=True)
    runner_parser.add_argument("--output", type=Path, required=True)
    runner_parser.set_defaults(handler=runner)
    return result


def main() -> None:
    args = parser().parse_args()
    args.binary = args.binary.resolve(strict=True)
    asyncio.run(args.handler(args))


if __name__ == "__main__":
    main()
