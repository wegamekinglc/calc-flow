"""Measure the prepared Python graph against liveness-aware prepared eager calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pyarrow as pa

import calc_flow as cf
from benchmarks.native_memory_profile import read_memory_status
from benchmarks.native_release_identity import release_identity
from calc_flow import array as a
from scripts.benchmark_suite.report import _paired_verdict
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import FULL_SHA, sha256_file

ROLES = ("open", "high", "low", "close")
ARMS = ("eager", "prepared_graph")
WORKLOADS = (
    ("indicators_32", 32, 512),
    ("indicators_8192_raw", 8192, 32),
    ("arithmetic_1048576", 2**20, 1),
)
ARITHMETIC = WORKLOADS[-1][0]
RAW = WORKLOADS[1][0]


def columns(size, phase=0):
    sequence = np.arange(size, dtype=np.float64) + phase
    opening = 50 + (sequence % 113) / 8
    closing = opening + ((sequence % 21) - 10) / 16
    high = np.maximum(opening, closing) + 0.75
    low = np.minimum(opening, closing) - 0.5
    return {
        name: np.frombuffer(value.tobytes(), dtype=np.float64)
        for name, value in zip(ROLES, (opening, high, low, closing), strict=True)
    }


def bind(values):
    return {name: a.asarray(value, copy=False) for name, value in values.items()}


def prepared(workload):
    runtime = cf.Runtime()
    a.register_native(runtime)
    opening, high, low, closing = inputs = tuple(
        cf.array_input(name, dtype="float64", shape=(None,)) for name in ROLES
    )
    bop = a.ta.bop(*inputs)
    program = cf.Program(workload, mode="batch")
    for expr in inputs:
        program = program.with_input(expr)
    if workload == ARITHMETIC:
        first = (bop + high - low) * closing / opening
        final = (first + high - low) * closing / opening
        program = program.output("signal", final)
    else:
        trend = a.ta.supertrend(high, low, closing)
        program = (
            program.output("bop", bop)
            .output("band", trend.supertrend)
            .output("direction", trend.trend)
            .output("engulfing", a.ta.cdlengulfing(*inputs))
        )
    return program.prepare_arrays(runtime=runtime).run


def eager(workload):
    bop = a.ta.bop.prepare()
    indicator_workload = workload != ARITHMETIC
    supertrend = a.ta.supertrend.prepare() if indicator_workload else None
    engulfing = a.ta.cdlengulfing.prepare() if indicator_workload else None

    def calculate(values):
        opening, high, low, closing = inputs = tuple(values[key] for key in ROLES)
        if workload == ARITHMETIC:
            value = bop(*inputs)
            for _ in range(2):
                value = a.add(value, high)
                value = a.subtract(value, low)
                value = a.multiply(value, closing)
                value = a.divide(value, opening)
            return {"signal": value}
        balance = bop(*inputs)
        band, direction = supertrend(high, low, closing)
        return {
            "bop": balance,
            "band": band,
            "direction": direction,
            "engulfing": engulfing(*inputs),
        }

    return calculate


def export(calculate, values):
    return {name: value.to_arrow() for name, value in calculate(values).items()}


def functions(workload, raw):
    owners = bind(raw)
    for name in ROLES:
        arrow = owners[name].to_arrow()
        address = arrow.buffers()[1].address + arrow.offset * 8
        if address != raw[name].ctypes.data:
            raise AssertionError(f"{name} failed the zero-copy input boundary")

    def exposed(calculate):
        def evaluate():
            values = bind(raw) if workload == RAW else owners
            return export(calculate, values)

        return evaluate

    return {
        name: exposed(factory(workload))
        for name, factory in zip(ARMS, (eager, prepared), strict=True)
    }


def validate(calls, workload, raw):
    reference, observed = (calls[name]() for name in ARMS)
    if tuple(reference) != tuple(observed):
        raise AssertionError("prepared graph output names or ordering differ")
    for key, expected in reference.items():
        if not observed[key].equals(expected):
            raise AssertionError(
                f"prepared graph changed values, dtype or nulls for {key}"
            )
    if workload == ARITHMETIC:
        opening, high, low, closing = (raw[name] for name in ROLES)
        value = (closing - opening) / (high - low)
        for _ in range(2):
            value = (value + high - low) * closing / opening
        np.testing.assert_allclose(reference["signal"].to_numpy(), value, rtol=1e-14)

    another_batch = bind(columns(len(raw["open"]), phase=7))
    plan_run = prepared(workload)
    first = export(plan_run, bind(raw))
    export(plan_run, another_batch)
    if any(not first[key].equals(expected) for key, expected in reference.items()):
        raise AssertionError("graph mutated a published result on rerun")


def time_per_call(evaluate, calls):
    started = perf_counter_ns()
    for _ in range(calls):
        evaluate()
    return (perf_counter_ns() - started) / calls


def collect_pairs(sample):
    result = []
    for round_index in range(2):
        rows = []
        for pair in range(10):
            order = ARMS if (round_index + pair) % 2 == 0 else ARMS[::-1]
            rows.append({arm: sample(arm) for arm in order})
        result.append(rows)
    return result


def summarize(rounds, extract=lambda value: value):
    return [
        {
            "median": {
                arm: statistics.median(extract(row[arm]) for row in rows)
                for arm in ARMS
            },
            "paired_percent": paired_round(
                *([extract(row[arm]) for row in rows] for arm in ARMS)
            ),
        }
        for rows in rounds
    ]


def time_workload(workload, size, iterations):
    raw = columns(size)
    calls = functions(workload, raw)
    validate(calls, workload, raw)
    for evaluate in calls.values():
        evaluate()
        evaluate()
    rounds = collect_pairs(lambda arm: time_per_call(calls[arm], iterations))
    summary = summarize(rounds)
    return {
        "workload": workload,
        "rows": size,
        "iterations": iterations,
        "input_sha256": hashlib.sha256(
            b"".join(raw[key].tobytes() for key in ROLES)
        ).hexdigest(),
        "sample_ns_per_call": rounds,
        "summary_ns_per_call": summary,
        "verdict": _paired_verdict([row["paired_percent"] for row in summary]),
    }


def profile_memory(arm):
    workload, size, _ = WORKLOADS[-1]
    raw = columns(size)
    calculate = dict(zip(ARMS, (eager, prepared), strict=True))[arm](workload)
    owners = bind(raw)
    status = Path("/proc/self/status")
    Path("/proc/self/clear_refs").write_text("5\n")
    before = read_memory_status(status.read_text())
    result = export(calculate, owners)
    after = read_memory_status(status.read_text())
    if result["signal"].type != pa.float64() or len(result["signal"]) != size:
        raise AssertionError("memory probe returned an unexpected graph output")
    return {
        "before_rss": before["rss_bytes"],
        "peak_rss": after["lifetime_peak_rss_bytes"],
        "delta_rss": after["lifetime_peak_rss_bytes"] - before["rss_bytes"],
    }


def sample_memory(arm):
    return json.loads(
        subprocess.check_output(
            [sys.executable, __file__, "--memory-child", arm], timeout=30
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-child", choices=ARMS)
    parser.add_argument("--build", type=Path, help="exact release build JSON")
    arguments = parser.parse_args()
    if arguments.memory_child:
        print(json.dumps(profile_memory(arguments.memory_child)))
        return
    if arguments.build is None:
        parser.error("--build is required for a benchmark run")
    identity = release_identity(arguments.build)
    build = identity["build"]
    source = {key: build.get(key, "") for key in ("source_sha", "source_tree")}
    if not all(
        isinstance(sha, str) and FULL_SHA.fullmatch(sha) for sha in source.values()
    ):
        parser.error("--build must record the prepared graph source SHA and tree")
    timing = [time_workload(*workload) for workload in WORKLOADS]
    memory = collect_pairs(sample_memory)
    print(
        json.dumps(
            {
                "python": sys.version,
                "numpy": np.__version__,
                "pyarrow": pa.__version__,
                "host": platform.platform(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "binary_sha256": identity["native_sha256"],
                "wheel_sha256": build["wheel_sha256"],
                **source,
                "study_sha256": sha256_file(Path(__file__)),
                "timing": timing,
                "memory": {
                    "samples_bytes": memory,
                    "summary_bytes": summarize(
                        memory, lambda sample: sample["peak_rss"]
                    ),
                    "median_growth_bytes": [
                        {
                            arm: statistics.median(
                                row[arm]["delta_rss"] for row in rows
                            )
                            for arm in ARMS
                        }
                        for rows in memory
                    ],
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
