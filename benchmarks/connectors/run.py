"""Run connector comparisons and retain machine-readable evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket

# Local fixture process management uses argv and the launcher contract.
import subprocess  # nosec B404
import sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parent
MATRIX = json.loads((ASSETS / "matrix.json").read_text())
ENGINES = ("calcflow", "arroyo", "risingwave")


def cpu_mask(value):
    cpus = set()
    for part in value.split(","):
        first, separator, last = part.partition("-")
        low, high = int(first), int(last) if separator else int(first)
        if not 0 <= low <= high < 65536:
            raise ValueError(value)
        cpus.update(range(low, high + 1))
    return cpus


def validate_resources(parser, args, engines):
    try:
        masks = [
            cpu_mask(value)
            for value in (args.engine_cpu, args.broker_cpu, args.observer_cpu)
        ]
        available = os.sched_getaffinity(0)
        if set.union(*masks) - available or sum(map(len, masks)) != len(
            set.union(*masks)
        ):
            raise ValueError("CPU budgets must be available and disjoint")
        ports = [29392, 29393]
        if "risingwave" in engines:
            ports.append(int(os.environ.get("RW_PORT", "14566")))
        if len(ports) != len(set(ports)):
            raise ValueError("broker and RisingWave ports must be distinct")
        for port in ports:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", port))
    except (ValueError, OSError) as error:
        parser.error(f"resource preflight: {error}")


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["matrix", *MATRIX["scenarios"]])
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--adapters",
        type=Path,
        help="Finite fixture adapter configuration for non-Kafka cases",
    )
    parser.add_argument("--rows", type=int, default=240_000)
    parser.add_argument(
        "--timeout", type=int, default=120, help="Engine timeout in seconds"
    )
    parser.add_argument(
        "--window-seconds", type=int, default=0, help="Zero measures full drain"
    )
    parser.add_argument("--engines", default=",".join(ENGINES))
    parser.add_argument("--engine-cpu", default="16-23")
    parser.add_argument("--broker-cpu", default="0-11")
    parser.add_argument("--observer-cpu", default="12-15")
    return parser


def validated_engines(parser, args):
    if args.output is None:
        parser.error("--output is required")
    engines = args.engines.split(",")
    if not engines or len(set(engines)) != len(engines) or set(engines) - set(ENGINES):
        parser.error("--engines needs distinct names from calcflow, arroyo, risingwave")
    if args.rows < 24 or args.rows % 24 or not 0 <= args.window_seconds < args.timeout:
        parser.error(
            "rows must be a positive multiple of 24 and window must fit the timeout"
        )
    return engines


def run_local(parser, args, output, engines, scenario):
    import local

    try:
        budgets = [
            cpu_mask(mask)
            for mask in (args.engine_cpu, args.broker_cpu, args.observer_cpu)
        ]
        return local.run(args, output, engines, scenario, MATRIX["versions"], budgets)
    except (
        KeyError,
        ValueError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        parser.error(str(error))


def blocked_results(args, output, engines, scenario):
    results = [
        {
            "scenario": args.scenario,
            "engine": engine,
            "status": "blocked" if scenario[engine] else "unsupported",
            "reason": scenario["blocker"]
            if scenario[engine]
            else "No matching connector",
        }
        for engine in engines
    ]
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(scenario["blocker"])
    return 2


def main() -> int:
    parser = argument_parser()
    args = parser.parse_args()
    if args.scenario == "matrix":
        print(json.dumps(MATRIX, indent=2))
        return 0
    engines = validated_engines(parser, args)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scenario = MATRIX["scenarios"][args.scenario]
    if args.adapters:
        if args.scenario == "kafka" or args.window_seconds:
            parser.error("--adapters is for non-Kafka finite-drain scenarios")
        import external

        return external.run(args, output, engines, scenario)
    if scenario.get("builtin") == "local":
        if args.window_seconds:
            parser.error("local source scenarios measure finite drain")
        return run_local(parser, args, output, engines, scenario)
    if scenario["blocker"]:
        return blocked_results(args, output, engines, scenario)
    return run_kafka(parser, args, output, engines)


def verify_versions(parser, env, engines):
    versions = {
        "kafka": [str(Path(env["KAFKA_HOME"]) / "bin/kafka-topics.sh"), "--version"],
        **({"arroyo": [env["ARROYO_BIN"], "--version"]} if "arroyo" in engines else {}),
        **(
            {"risingwave": [env["RW_BIN"], "--version"]}
            if "risingwave" in engines
            else {}
        ),
    }
    actual = {}
    for name, command in versions.items():
        # The operator-selected engine executable receives only --version.
        # nosemgrep: dangerous-subprocess-use-audit
        actual[name] = subprocess.check_output(  # nosec B603
            # Version probes use resolved paths and the local benchmark environment.
            # nosemgrep: dangerous-subprocess-use-tainted-env-args
            command,
            env=env,
            text=True,
            timeout=20,
        ).strip()
        if MATRIX["versions"][name] not in actual[name]:
            parser.error(f"{name} version mismatch: {actual[name]}")
    return actual


def run_kafka(parser, args, output, engines):
    from external import executable

    required = {"KAFKA_HOME", "JAVA_HOME", "CALC_FLOW_BENCH_BIN"}
    if "arroyo" in engines:
        required.add("ARROYO_BIN")
    if "risingwave" in engines:
        required.add("RW_BIN")
    missing = sorted(key for key in required if not os.environ.get(key))
    if missing:
        parser.error(f"set {', '.join(missing)}")
    validate_resources(parser, args, engines)
    env = dict(
        os.environ,
        CONNECTOR_OUTPUT=str(output),
        CONNECTOR_ROWS=str(args.rows),
        CONNECTOR_TIMEOUT=str(args.timeout),
        CONNECTOR_WINDOW=str(args.window_seconds),
        CONNECTOR_ENGINES=args.engines,
        ENGINE_CPU=args.engine_cpu,
        BROKER_CPU=args.broker_cpu,
        WATCH_CPU=args.observer_cpu,
        COMPARE_PYTHON=sys.executable,
        CONNECTOR_TASKSET_BIN=executable("taskset"),
    )
    for key in required:
        env[key] = str(Path(env[key]).resolve())
    actual = verify_versions(parser, env, engines)
    # Resolved Git runs a fixed rev-parse command in the checkout.
    # nosemgrep: dangerous-subprocess-use-audit
    revision = subprocess.check_output(  # nosec B603
        [executable("git"), "-C", str(ASSETS), "rev-parse", "HEAD"], text=True
    ).strip()
    with Path(env["CALC_FLOW_BENCH_BIN"]).open("rb") as binary:
        checksum = hashlib.file_digest(binary, "sha256").hexdigest()
    (output / "configuration.json").write_text(
        json.dumps(
            {
                "versions": actual,
                "checkout": revision,
                "fixture_binary_sha256": checksum,
                "parameters": vars(args),
            },
            default=str,
            indent=2,
        )
        + "\n"
    )
    # Resolved Bash runs the checked-in Kafka fixture script.
    # nosemgrep: dangerous-subprocess-use-audit
    return subprocess.run(  # nosec B603
        [executable("bash"), str(ASSETS / "kafka.sh")], env=env, check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
