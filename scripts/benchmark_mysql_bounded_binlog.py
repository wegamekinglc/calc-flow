"""Record the raw MySQL binlog probe and its independently verified fixture."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from subprocess import CalledProcessError  # nosec B404

from scripts.benchmark_mysql_binlog_driver import ROOT, SOURCES, provenance
from scripts.toolkit import command_output, linear_percentile, sha256_file, write_json

PROFILE = ROOT / "benchmarks/mysql-binlog-driver"
PLAN = PROFILE / "bounded-plan.json"
BOUNDED_SOURCES = (
    PLAN,
    PROFILE / "setup-tls.sh",
    PROFILE / "bounded-account.sql",
    PROFILE / "probe/src/bounded.rs",
    *sorted((PROFILE / "probe/src/bounded").glob("*.rs")),
    Path(__file__).resolve(),
)


def verified_samples(raw, plan):
    bounded = raw["bounded"]
    if len(bounded["samples"]) != plan["samples"]:
        raise ValueError("bounded probe sample count differs from the fixed plan")
    if bounded["admitted_warmups"] != plan["warmups"]:
        raise ValueError("bounded probe warmup count differs from the fixed plan")
    if bounded["decoded_limit"] != plan["max_advertised_decoded_bytes"]:
        raise ValueError("unexpected decoded-byte admission bound")
    if bounded["raw_limit"] != plan["max_physical_payload_bytes"]:
        raise ValueError("unexpected physical packet bound")
    validate_proofs(raw, plan)
    samples = bounded["samples"]
    reference = samples[0]
    if not all(valid_admission(sample, reference, plan) for sample in samples):
        raise ValueError("unverified admitted packet")
    return samples


def validate_proofs(raw, plan):
    tls = raw["tls"]
    if tls != {
        "first_authentication": "full",
        "wrong_identity_rejected": True,
        "untrusted_ca_rejected": True,
    }:
        raise ValueError("missing full TLS authentication or certificate check")
    bounded = raw["bounded"]
    rejected = bounded["rejected"]
    if (
        rejected["verified_rows"] != plan["oversized_proof_rows"]
        or rejected["payload_crc32"] is not None
        or not rejected["decoded_limit_rejection"]
        or rejected["decoded_bytes"] <= bounded["decoded_limit"]
    ):
        raise ValueError("missing pre-expansion oversized transaction rejection")
    idle = bounded["idle"]
    if not idle["pending_read_cancelled"] or not idle["server_connection_gone"]:
        raise ValueError("idle binlog dump did not stop")


def valid_admission(sample, reference, plan):
    return (
        sample["verified_rows"] == plan["rows"]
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


def seal(binary, cpu):
    identity = provenance(binary)
    identity["argv"].append("--bounded")
    identity["runner_cpu_affinity"] = sorted(os.sched_getaffinity(0))
    identity["worker_cpu"] = cpu
    identity["source_sha256"] = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in (*SOURCES, *BOUNDED_SOURCES)
    }
    identity["ca_sha256"] = sha256_file(Path(os.environ["CALC_FLOW_MYSQL_BINLOG_CA"]))
    return identity


def invoke(binary, output, budget, cpu):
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
        "--bounded",
    ]
    try:
        raw = command_output(command, cwd=ROOT, timeout=budget)
    except CalledProcessError as error:
        (output / "worker-error.log").write_text(error.stderr or "", encoding="utf-8")
        raise RuntimeError(
            f"bounded binlog probe exited with {error.returncode}"
        ) from error
    (output / "raw.json").write_text(raw + "\n", encoding="utf-8")
    user, system, rss_kib = map(float, usage.read_text().split(","))
    return json.loads(raw), {"cpu_seconds": user + system, "peak_rss_kib": rss_kib}


def run(binary, output, cpu):
    plan = json.loads(PLAN.read_text())
    output.mkdir(parents=True, exist_ok=False)
    identity = seal(binary, cpu)
    write_json(output / "provenance.json", identity)
    began = time.monotonic()
    raw, resources = invoke(
        binary, output, plan["outer_wall_clock_budget_seconds"], cpu
    )
    elapsed = time.monotonic() - began
    samples = verified_samples(raw, plan)
    if seal(binary, cpu) != identity:
        raise ValueError("bounded probe artifact identity changed")
    times = [s["elapsed_ns"] / 1_000_000 for s in samples]
    report = {
        "kind": plan["kind"],
        "samples": len(times),
        "median_ms": linear_percentile(times, 0.5),
        "p95_ms": linear_percentile(times, 0.95),
        "worker_wall_clock_seconds": elapsed,
        **resources,
    }
    write_json(output / "summary.json", report)
    print(json.dumps(report, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    run(args.binary.resolve(strict=True), args.output.resolve(), args.cpu)


if __name__ == "__main__":
    main()
