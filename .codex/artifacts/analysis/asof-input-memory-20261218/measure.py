"""Measure native SQL ASOF input layouts using the standard oracle."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

from scripts.benchmark_suite.report import ROUNDS, SAMPLES, _paired_verdict
from scripts.benchmark_suite.statistics import paired_round
from scripts.toolkit import linear_percentile

CASES = {
    "reverse": (1_000_000, "CalcFlowAsofJoinExec"),
    "single": (1_000_000, "CalcFlowAsofJoinExec"),
    "ordered": (1_000_000, "CalcFlowOrderedAsofExec"),
    "interval": (128_000, "CalcFlowBandJoinExec"),
}
ARMS = ("base", "candidate")
CORES = (20, 22, 24, 26)
# Amortize the short control paths over a comparable amount of engine
# time per observation. All individual calls and outliers are retained.
CALLS = {"reverse": 3, "single": 3, "ordered": 24, "interval": 18}


def memory():
    import psutil

    if psutil.virtual_memory().available < 4 << 30:
        raise MemoryError("less than 4 GiB available")
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"VmHWM", "VmRSS", "RssAnon", "RssFile"}:
            fields[key] = int(value.split()[0])
    if fields["VmHWM"] > 24 << 20:
        raise MemoryError("RSS above 24 GiB")
    return fields


def one(case, check_order):
    before = memory()
    Path("/proc/self/clear_refs").write_text("5")
    start = time.perf_counter_ns()
    result = case.calculate()
    ns = time.perf_counter_ns() - start
    output = memory()
    checked = case.validate(result)
    if not checked["passed"]:
        raise ValueError(checked)
    if check_order and not result["sequence"].equals(case.data.table["sequence"]):
        raise ValueError("left row order changed")
    chunks = [b.num_rows for b in result.to_batches()]
    del result
    return dict(
        ns=ns,
        before=before,
        output=output,
        released=memory(),
        oracle=checked,
        chunks=hashlib.sha256(json.dumps(chunks).encode()).hexdigest(),
    )


def plan(case, scenario, expected):
    from benchmarks.engine_comparison import sql_query
    from calc_flow import Batch, PipelineBuilder

    pipeline = (
        PipelineBuilder("suite-sql")
        .with_datafusion_config(
            target_partitions=4, batch_size=8192, collect_diagnostics=True
        )
        .sql("query", sql_query(scenario), aliases=("input", "reference"))
        .compile_batch()
    )
    batch = Batch.from_pyarrow(case.data.table)
    result = pipeline.execute({"input": batch, "reference": batch})
    case.validate(result.outputs["output"].to_pyarrow())
    (metric,) = result.datafusion_metrics
    if expected not in metric["physical_plan"]:
        raise ValueError(metric["physical_plan"])
    return metric["physical_plan"]


def worker(label, sha):
    import pyarrow as pa

    from benchmarks.engine_comparison import EngineCase, _calc_flow
    from calc_flow import _native

    with Path(_native.__file__).open("rb") as extension:
        digest = hashlib.file_digest(extension, "sha256").hexdigest()
    if digest != sha or sorted(os.sched_getaffinity(0)) != list(CORES):
        raise RuntimeError("extension or CPU mismatch")
    rows, expected = CASES[label]
    scenario = "interval_join" if label == "interval" else "asof_join"
    config = dict(backend="calc-flow-sql", scenario=scenario, rows=rows)
    with tempfile.TemporaryDirectory(dir="target") as root:
        case = EngineCase(config, Path(root))
        try:
            check = label in ("reverse", "single")
            if check:
                table = pa.Table.from_batches(case.data.table.to_batches()[::-1])
                if label == "single":
                    table = table.combine_chunks()
                case.data = replace(case.data, table=table)
            case.calculate = _calc_flow(case.data, scenario, 4)
            print(
                json.dumps([b.num_rows for b in case.data.table.to_batches()]),
                flush=True,
            )
            for command in sys.stdin:
                if command.strip() == "plan":
                    print(json.dumps(plan(case, scenario, expected)), flush=True)
                    return
                calls = [one(case, check) for _ in range(CALLS[label])]
                print(json.dumps(calls), flush=True)
        finally:
            case.close()


@contextmanager
def launch(arm, label, sha):
    command = [
        "taskset",
        "-c",
        ",".join(map(str, CORES)),
        sys.executable,
        __file__,
        label,
        sha,
    ]
    env = dict(os.environ, PYTHONPATH=f"target/{arm}:.", TOKIO_WORKER_THREADS="4")
    with subprocess.Popen(
        command, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        try:
            yield proc
            proc.stdin.close()
            if proc.wait(timeout=10):
                raise RuntimeError("worker failure")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def receive(proc, command):
    print(command, file=proc.stdin, flush=True)
    return json.loads(proc.stdout.readline())


def run_round(label, shas, number):
    with ExitStack() as stack:
        procs = {a: stack.enter_context(launch(a, label, shas[a])) for a in ARMS}
        blocks = [json.loads(p.stdout.readline()) for p in procs.values()]
        if blocks[0] != blocks[1]:
            raise ValueError("input blocks differ")
        samples = []
        for i in range(SAMPLES + 1):
            order = ARMS if (i + number) % 2 else ARMS[::-1]
            pair = {a: receive(procs[a], "sample") for a in order}
            if (
                label in ("reverse", "single")
                and len({v["chunks"] for group in pair.values() for v in group}) != 1
            ):
                raise ValueError("output batches differ")
            samples.append(pair)
        plans = {a: receive(p, "plan") for a, p in procs.items()}
    return dict(blocks=blocks[0], samples=samples, plans=plans)


def times(data, arm):
    return [mean(v["ns"] for v in sample[arm]) / 1e6 for sample in data["samples"][1:]]


def summarize(label, series):
    summary = dict(
        label=label, verdict=_paired_verdict([s["interval"] for s in series])
    )
    for a in ARMS:
        values = [v for r in series for v in times(r, a)]
        calls = [v for r in series for sample in r["samples"][1:] for v in sample[a]]
        summary[a] = dict(
            p50=median(values),
            p95=linear_percentile(values, 0.95),
            rows_s=1000 * CASES[label][0] / mean(values),
            peak_mib=median(v["output"]["VmHWM"] for v in calls) / 1024,
            cold_delta_mib=[
                (v["output"]["VmHWM"] - v["before"]["VmRSS"]) / 1024
                for r in series
                for v in r["samples"][0][a][:1]
            ],
        )
    return summary


def deadline(*_):
    raise TimeoutError("time exceeded")


def main():
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(580)
    start = time.monotonic()
    shas = {
        a: hashlib.sha256(
            Path(f"target/{a}/calc_flow/_native.so").read_bytes()
        ).hexdigest()
        for a in ARMS
    }
    print(json.dumps(shas), flush=True)
    for label in CASES:
        series = []
        for i in range(ROUNDS):
            data = run_round(label, shas, i)
            data["interval"] = paired_round(*(times(data, a) for a in ARMS))
            print(json.dumps(dict(label=label, round=i + 1, **data)), flush=True)
            series.append(data)
        print(json.dumps(summarize(label, series)), flush=True)
    print(json.dumps(dict(seconds=time.monotonic() - start)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
