"""Replay the fixed rolling comparison on two installed builds."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts.benchmark_suite.catalog import engine_cases, worker_thread_count
from scripts.benchmark_suite.issue406_measurement import (
    PhaseClock,
    validate_cpu_evidence,
)
from scripts.benchmark_suite.report import ROUNDS, SAMPLES

CASES = (
    ("sma20", 1),
    ("sma20", 2),
    ("sma20", 4),
    ("sma20/cpu-2", 2),
    ("sma20/small", 4),
)
OUT = Path(os.environ["ROLLING_OUT"])
ARMS = ("base", "candidate")


def fingerprint(table):
    """Check schema, validity and every non-null value in delivery order."""
    import pyarrow as pa

    digest = hashlib.sha256(table.schema.serialize())
    for column in table.columns:
        values = column.combine_chunks()
        for arr in (values.is_valid(), values.drop_null()):
            buf = pa.BufferOutputStream()
            batch = pa.record_batch([arr], names=["x"])
            with pa.ipc.new_stream(buf, batch.schema) as stream:
                stream.write_batch(batch)
            digest.update(buf.getvalue())
    return digest.hexdigest()


def observe(status):
    if (
        status["task_errors"]
        or status["metrics_overflowed"]
        or status["checkpoint"]["last_completed_epoch"] is not None
    ):
        raise ValueError("unexpected job state or cut")
    numeric = next(iter(status["rolling_metrics"].values()), {}).get("watermark", {})
    return dict(
        operator_us=sum(
            o["processing_duration_micros"] for o in status["operators"].values()
        ),
        wm_us=sum(
            o["watermark_processing_duration_micros"]
            for o in status["operators"].values()
        ),
        sink_us=sum(o["write_duration_micros"] for o in status["sinks"].values()),
        blocked_us=sum(e["blocked_duration_micros"] for e in status["edges"].values()),
        rolling_lanes=numeric.get("numeric_lanes_started", 0),
        parallel_rows=numeric.get("numeric_parallel_rows", 0),
        batches=sum(o["delivered_batches"] for o in status["sinks"].values()),
    )


def worker(arm, name, threads):
    import benchmarks.engine_stream as es
    import calc_flow._native as native
    from benchmarks.engine_comparison import EngineCase

    lib = Path(os.environ[arm.upper() + "_SITE"]) / "calc_flow/_native.so"
    if Path(native.__file__).resolve() != lib.resolve():
        raise ValueError("wrong installation")
    cpus = [20, 22] if name.endswith("/cpu-2") else [20, 22, 24, 26]
    if sorted(os.sched_getaffinity(0)) != cpus:
        raise ValueError("worker CPU affinity differs from plan")
    size = 10_000 if name.endswith("/small") else 1_000_000
    name = name.split("/")[0]
    backend = "calc-flow-stream" + ("-1t" if threads == 1 else "")
    case = next(
        c for c in engine_cases(size) if c["id"] == f"engines/{size}/{backend}/{name}"
    )
    # The catalog has only 1T and 4T fixtures. At 2T reuse the ordinary
    # 4T inputs and set Tokio's process environment before Python starts.
    catalog_threads = 4 if threads == 2 else threads
    if worker_thread_count(case) != catalog_threads or threads != int(
        os.environ["TOKIO_WORKER_THREADS"]
    ):
        raise ValueError("wrong thread count")
    ready = es._measure_ready_clock
    extra = {}

    async def timed(bindings, **kw):
        result = await ready(bindings, phase_clock=PhaseClock, **kw)
        cpu = result[2]["cpu_evidence"]
        validate_cpu_evidence(cpu, threads=len(cpus), budget=float(len(cpus)))
        extra.update(
            cpu_seconds=cpu["process_cpu_seconds"],
            clock_wall=cpu["wall_seconds"],
            digest=fingerprint(result[0]),
            **observe(bindings.job.status()),
        )
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(es, "_measure_ready_clock", timed))
        path = stack.enter_context(tempfile.TemporaryDirectory(dir=OUT))
        harness = EngineCase(case, Path(path))
        stack.callback(harness.close)
        for line in sys.stdin:
            if line.strip() == "stop":
                break
            extra.clear()
            sample = harness.sample()
            if not sample["correctness"]["passed"]:
                raise ValueError(sample["correctness"])
            record = dict(
                seconds=sample["seconds"],
                **sample["correctness"],
                **extra,
                peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            print(json.dumps(record, allow_nan=False), flush=True)
        harness.finish()


def finish(proc):
    if proc.poll() is None:
        proc.stdin.write("stop\n")
        proc.stdin.flush()
    if proc.wait(timeout=20) != 0:
        raise RuntimeError("worker failed")


def run_case(name, threads):
    rows = []
    reference = None
    for rnd in range(ROUNDS):
        with ExitStack() as stack:
            children = {}
            order = ARMS if rnd == 0 else ARMS[::-1]
            for arm in order:
                log = OUT / f"{name.replace('/', '_')}-{threads}-{rnd}-{arm}.log"
                env = dict(
                    os.environ,
                    TOKIO_WORKER_THREADS=str(threads),
                    PYTHONPATH=os.environ[arm.upper() + "_SITE"]
                    + os.pathsep
                    + os.environ["PYTHONPATH"],
                )
                command = [sys.executable, "-P", __file__, arm, name, str(threads)]
                if name.endswith("/cpu-2"):
                    command = ["taskset", "-c", "20,22", *command]
                proc = subprocess.Popen(
                    command,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    stderr=stack.enter_context(log.open("x")),
                )
                stack.callback(finish, proc)
                children[arm] = proc, log
            for pair in range(SAMPLES + 1):
                for position, arm in enumerate(
                    order if pair == 0 or pair % 2 else order[::-1]
                ):
                    proc, log = children[arm]
                    proc.stdin.write("sample\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError(log.read_text())
                    sample = json.loads(line)
                    hit = sample["rolling_lanes"] > 0
                    expected = (
                        arm == "candidate"
                        and threads > 1
                        and not name.endswith("/small")
                    )
                    if (sample["rolling_lanes"], sample["parallel_rows"]) != (
                        (threads, 999_936) if expected else (0, 0)
                    ):
                        raise ValueError(
                            f"unexpected numeric work {name} {threads} {arm} {sample}"
                        )
                    key = (sample["digest"], sample["rows"], sample["batches"])
                    if reference is None:
                        reference = key
                    if key != reference:
                        raise ValueError(f"mismatched output {name} {key} {reference}")
                    rows.append(
                        dict(
                            case=name,
                            threads=threads,
                            round=rnd + 1,
                            pair=pair,
                            position=position,
                            arm=arm,
                            parallel_hit=int(hit),
                            **sample,
                        )
                    )
    return rows


def run(cases):
    if sorted(os.sched_getaffinity(0)) != [20, 22, 24, 26]:
        raise ValueError("CPU affinity differs from plan")
    start = time.monotonic()
    with (OUT / "samples.csv").open("x", newline="") as f:
        for index, (name, threads) in enumerate(cases):
            rows = run_case(name, threads)
            if index == 0:
                writer = csv.DictWriter(f, rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(
                name, threads, len(rows), round(time.monotonic() - start, 2), flush=True
            )


if __name__ == "__main__":
    if len(sys.argv) == 4:
        worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) == 1:
        run(CASES)
    else:
        raise SystemExit("usage: measure.py")
