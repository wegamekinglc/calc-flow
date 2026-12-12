"""Record the raw MySQL binlog probe and its independently verified fixture."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import time
from pathlib import Path
from subprocess import Popen  # nosec B404

from scripts.benchmark_mysql_binlog_driver import ROOT, SOURCES, provenance
from scripts.toolkit import linear_percentile, sha256_file, write_json

PROFILE = ROOT / "benchmarks/mysql-binlog-driver"
PLAN = PROFILE / "bounded-plan.json"
ZSTD_PLAN = PROFILE / "bounded-zstd-plan.json"
CHANGES_PLAN = PROFILE / "bounded-changes-plan.json"
BOUNDED_SOURCES = (
    PLAN,
    PROFILE / "setup-tls.sh",
    PROFILE / "bounded-account.mysql.txt",
    PROFILE / "bounded-changes-account.mysql.txt",
    PROFILE / "probe/src/bounded.rs",
    *sorted((PROFILE / "probe/src/bounded").glob("*.rs")),
    *sorted((PROFILE / "probe/src/bounded/fixtures").glob("*.bin")),
    Path(__file__).resolve(),
)


def verified_samples(raw, plan):
    bounded = raw["bounded"]
    validate_shape(bounded, plan)
    validate_session(raw)
    if "row_change_limit" in plan:
        return verified_changes(bounded, plan)
    validate_rejection(bounded, plan)
    samples = bounded["samples"]
    reference = samples[0]
    if not all(valid_admission(sample, reference, plan) for sample in samples):
        raise ValueError("unverified admitted packet")
    if "max_window_log" in plan:
        verify_expansion(bounded, samples, plan["max_window_log"])
    return samples


def validate_shape(bounded, plan):
    if len(bounded["samples"]) != plan["samples"]:
        raise ValueError("bounded probe sample count differs from the fixed plan")
    if bounded["admitted_warmups"] != plan["warmups"]:
        raise ValueError("bounded probe warmup count differs from the fixed plan")
    if bounded["decoded_limit"] != plan["max_advertised_decoded_bytes"]:
        raise ValueError("unexpected decoded-byte admission bound")
    if bounded["raw_limit"] != plan["max_physical_payload_bytes"]:
        raise ValueError("unexpected physical packet bound")


def validate_session(raw):
    tls = raw["tls"]
    if tls != {
        "first_authentication": "full",
        "wrong_identity_rejected": True,
        "untrusted_ca_rejected": True,
    }:
        raise ValueError("missing full TLS authentication or certificate check")
    idle = raw["bounded"]["idle"]
    if not idle["pending_read_cancelled"] or not idle["server_connection_gone"]:
        raise ValueError("idle binlog dump did not stop")


def validate_rejection(bounded, plan):
    rejected = bounded["rejected"]
    if (
        rejected["verified_rows"] != plan["oversized_proof_rows"]
        or rejected["payload_crc32"] is not None
        or not rejected["decoded_limit_rejection"]
        or rejected["decoded_bytes"] <= bounded["decoded_limit"]
    ):
        raise ValueError("missing pre-expansion oversized transaction rejection")


def verified_changes(bounded, plan):
    controls = {
        "missing_xid_unchanged": True,
        "replayed_after_drop": True,
        "row_budget_unchanged": True,
        "oversized_rows": plan["row_change_limit"] + 1,
        "outer_ddl_rejected": True,
    }
    if (
        bounded["controls"] != controls
        or bounded["row_change_limit"] != plan["row_change_limit"]
    ):
        raise ValueError("incorrect partial, oversized transaction, or DDL behavior")
    samples = bounded["samples"]
    if not all(matches_changes(sample, bounded, plan) for sample in samples):
        raise ValueError("unverified committed change sample")
    return samples


def matches_changes(sample, bounded, plan):
    return (
        sample["auth"] == "fast"
        and sample["verified_changes"] == plan["verified_changes"]
        and sample["verified_sha256"] == bounded["oracle_changes_sha256"]
        and 0 < sample["decoded_bytes"] <= plan["max_advertised_decoded_bytes"]
        and 0 < sample["inner_elapsed_ns"] <= sample["elapsed_ns"]
        and sample["end"] == bounded["oracle_cut"]
        and sample["end"] > 0
    )


def verify_expansion(bounded, samples, max_window_log):
    oracle = bounded.get("oracle_decoded_sha256")
    if not oracle or len(oracle) != 64 or bounded["rejected"].get("zstd") is not None:
        raise ValueError(
            "missing independent byte oracle or expansion of oversized frame"
        )
    if not all(matches_expansion(sample, oracle, max_window_log) for sample in samples):
        raise ValueError(
            "decoded bytes or window admission differ from the verified fixture"
        )


def matches_expansion(sample, oracle, max_window_log):
    decoded = sample.get("zstd")
    return (
        decoded is not None
        and decoded["decoded_sha256"] == oracle
        and decoded["decoded_bytes"] == sample["decoded_bytes"]
        and decoded["max_window_log"] == max_window_log
        and 0 < decoded["decode_elapsed_ns"] <= sample["elapsed_ns"]
    )


def valid_admission(sample, reference, plan):
    return (
        sample["verified_rows"] == plan["rows"]
        and sample["auth"] == "fast"
        and sample["payload_crc32"] is not None
        and not sample["decoded_limit_rejection"]
        and 0 < sample["decoded_bytes"] <= plan["max_advertised_decoded_bytes"]
        and 0 < sample["event_bytes"] < plan["max_physical_payload_bytes"]
        and sample["elapsed_ns"] > 0
        and same_frame(sample, reference)
    )


def same_frame(left, right):
    return all(
        left[name] == right[name]
        for name in ("event_bytes", "decoded_bytes", "end", "payload_crc32")
    )


def seal(binary, cpu, mode, plan_path):
    identity = provenance(binary)
    identity["argv"].append(mode)
    identity["runner_cpu_affinity"] = sorted(os.sched_getaffinity(0))
    identity["worker_cpu"] = cpu
    identity["source_sha256"] = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in (*SOURCES, *BOUNDED_SOURCES, plan_path)
    }
    identity["ca_sha256"] = sha256_file(Path(os.environ["CALC_FLOW_MYSQL_BINLOG_CA"]))
    return identity


def invoke(binary, output, budget, cpu, mode="--bounded"):
    usage = output / "usage.csv"
    command = [
        "taskset",
        "-c",
        str(cpu),
        "/usr/bin/time",
        "-f",
        "%U,%S,%M",
        "-o",
        str(usage),
        str(binary),
        mode,
    ]
    raw_path = output / "raw.json"
    with (
        raw_path.open("w", encoding="utf-8") as stdout,
        (output / "worker-error.log").open("w", encoding="utf-8") as stderr,
    ):
        status = run_worker(command, stdout, stderr, budget)
    if status:
        raise RuntimeError(f"bounded binlog probe exited with {status}")
    user, system, rss_kib = map(float, usage.read_text().split(","))
    return json.loads(raw_path.read_text()), {
        "cpu_seconds": user + system,
        "peak_rss_kib": rss_kib,
    }


def run_worker(command, stdout, stderr, budget):
    process = None
    cancelled = None

    def cancel(signum, _frame):
        nonlocal cancelled
        if cancelled is None:
            cancelled = signum
            if process is not None:
                raise SystemExit(128 + signum)

    handlers = {
        signum: signal.signal(signum, cancel)
        for signum in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        process = Popen(  # nosec B603  # nosemgrep
            command,  # nosemgrep: dangerous-subprocess-use-tainted-env-args
            cwd=ROOT,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        if cancelled is not None:
            raise SystemExit(128 + cancelled)
        status = process.wait(timeout=budget)
    finally:
        owned, process = process, None
        try:
            settle_group(owned)
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    if cancelled is not None:
        raise SystemExit(128 + cancelled)
    return status


def settle_group(process):
    if process is None:
        return
    if signal_group(process.pid, signal.SIGTERM):
        terminate_descendants(process)
    process.wait(timeout=2)


def terminate_descendants(process):
    deadline = time.monotonic() + 0.75
    while time.monotonic() < deadline:
        process.poll()
        if not signal_group(process.pid, 0):
            return
        time.sleep(0.01)
    signal_group(process.pid, signal.SIGKILL)


def signal_group(group, signum):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(group, signum)
        return True
    return False


def run(binary, output, cpu, profile):
    plan_path, mode = {
        "raw": (PLAN, "--bounded"),
        "zstd": (ZSTD_PLAN, "--bounded-zstd"),
        "changes": (CHANGES_PLAN, "--bounded-changes"),
    }[profile]
    plan = json.loads(plan_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    identity = seal(binary, cpu, mode, plan_path)
    write_json(output / "provenance.json", identity)
    began = time.monotonic()
    raw, resources = invoke(
        binary, output, plan["outer_wall_clock_budget_seconds"], cpu, mode
    )
    elapsed = time.monotonic() - began
    samples = verified_samples(raw, plan)
    if seal(binary, cpu, mode, plan_path) != identity:
        raise ValueError("bounded probe artifact identity changed")
    report = summarize(samples, plan, elapsed, resources)
    write_json(output / "summary.json", report)
    print(json.dumps(report, sort_keys=True))


def summarize(samples, plan, elapsed, resources):
    times = [s["elapsed_ns"] / 1_000_000 for s in samples]
    report = {
        "kind": plan["kind"],
        "samples": len(times),
        "median_ms": linear_percentile(times, 0.5),
        "p95_ms": linear_percentile(times, 0.95),
        "worker_wall_clock_seconds": elapsed,
        **resources,
    }
    if "max_window_log" in plan:
        decode_times = [
            sample["zstd"]["decode_elapsed_ns"] / 1_000_000 for sample in samples
        ]
        report.update(
            decode_median_ms=linear_percentile(decode_times, 0.5),
            decode_p95_ms=linear_percentile(decode_times, 0.95),
        )
    if "row_change_limit" in plan:
        inner_times = [sample["inner_elapsed_ns"] / 1_000_000 for sample in samples]
        report.update(
            inner_median_ms=linear_percentile(inner_times, 0.5),
            inner_p95_ms=linear_percentile(inner_times, 0.95),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--profile", choices=("raw", "zstd", "changes"), default="raw")
    args = parser.parse_args()
    run(args.binary.resolve(strict=True), args.output.resolve(), args.cpu, args.profile)


if __name__ == "__main__":
    main()
