"""Compare dense tumbling sums and checkpoint cleanup against main."""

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
from contextlib import ExitStack, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

from scripts.benchmark_suite.issue406_measurement import (
    PhaseClock,
    validate_cpu_evidence,
)
from scripts.benchmark_suite.report import ROUNDS, SAMPLES

CASES = (("sum", 4), ("sum", 2), ("group", 4), ("shards", 4), ("tail", 4))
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
    )


def worker(arm, name, threads):

    import benchmarks.engine_stream as es
    import calc_flow._native as native
    from benchmarks.engine_comparison import EngineCase
    from scripts.benchmark_suite.catalog import engine_cases

    lib = Path(os.environ[arm.upper() + "_SITE"]) / "calc_flow/_native.so"
    if Path(native.__file__).resolve() != lib.resolve():
        raise ValueError("wrong installation")
    cpus = [20, 22, 24, 26][:threads]
    if sorted(os.sched_getaffinity(0)) != cpus:
        raise ValueError("worker CPU affinity differs from plan")
    if threads != int(os.environ["TOKIO_WORKER_THREADS"]) or threads not in (1, 2, 4):
        raise ValueError("wrong worker count")
    scenario = "group_by" if name == "group" else "window_sum"
    n = 1_000_000 if name in ("group", "tail") else 10_000_000
    spec = next(
        c
        for c in engine_cases(n)
        if c["id"] == f"engines/{n}/calc-flow-stream/{scenario}"
    )
    case = EngineCase(spec, OUT)
    if name == "tail":
        # Exchange two entire rows of one tick, preserving the per-key price
        # sequence and the oracle but breaking the last full tile.
        import numpy as np

        indices = np.arange(n)
        end = n // 512 * 512
        indices[end - 2 : end] = indices[end - 2 : end][::-1].copy()
        events = es.stream_events(
            case.data.table.take(indices), case.data.entities, close_windows=True
        )
        case.streams = {"input": events}
    sharding = (
        patch.object(
            es, "StreamingRunner", partial(es.StreamingRunner, window_key_sharding=True)
        )
        if name == "shards"
        else nullcontext()
    )
    ready_peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("ready", flush=True)
    ready = es._measure_ready_clock
    extra = {}

    async def timed(bindings, **kwargs):
        result = await ready(bindings, phase_clock=PhaseClock, **kwargs)
        cpu = result[2]["cpu_evidence"]
        validate_cpu_evidence(cpu, threads=threads, budget=float(max(2, threads)))
        status = bindings.job.status()
        extra.update(
            cpu_seconds=cpu["process_cpu_seconds"],
            clock_wall=cpu["wall_seconds"],
            digest=fingerprint(result[0]),
            batches=len(bindings.sink.tables),
            batch_rows="|".join(str(t.num_rows) for t in bindings.sink.tables),
            **observe(status),
        )
        return result

    with sharding, patch.object(es, "_measure_ready_clock", timed):
        for line in sys.stdin:
            if line.strip() == "stop":
                case.close()
                return
            extra.clear()
            print("SAMPLE", line.strip(), file=sys.stderr, flush=True)
            with tempfile.TemporaryDirectory(dir=OUT) as root:
                case.root = Path(root)
                table, seconds = case._stream()[:2]
            err = case.validate(table)["max_abs_error"]
            row = dict(
                seconds=seconds,
                rows=table.num_rows,
                max_abs_error=err,
                passed=True,
                **extra,
                ready_peak_kib=ready_peak_kib,
                peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            del table
            print(json.dumps(row, allow_nan=False), flush=True)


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
                log = OUT / f"{name}-{threads}-{rnd}-{arm}.log"
                env = dict(
                    os.environ,
                    TOKIO_WORKER_THREADS=str(threads),
                    PYTHONPATH=os.environ[arm.upper() + "_SITE"]
                    + os.pathsep
                    + os.environ["PYTHONPATH"],
                )
                command = [sys.executable, "-P", __file__, arm, name, str(threads)]
                if threads < 4:
                    affinity = "20" if threads == 1 else "20,22"
                    command = ["taskset", "-c", affinity, *command]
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
            for proc, log in children.values():
                if proc.stdout.readline().strip() != "ready":
                    raise RuntimeError(log.read_text())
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
                    key = (sample["digest"], sample["rows"], sample["batch_rows"])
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
    OUT = Path(os.environ["ROLLING_OUT"])
    if len(sys.argv) == 4:
        worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) == 1:
        run(CASES)
    else:
        raise SystemExit("usage: measure.py")
