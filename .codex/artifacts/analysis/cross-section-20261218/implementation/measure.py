"""Compare exact-time cross-section kernels using the maintained workers."""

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
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts.benchmark_suite.issue406_measurement import (
    PhaseClock,
    validate_cpu_evidence,
)
from scripts.benchmark_suite.report import ROUNDS, SAMPLES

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


def order_worker(name):
    from benchmarks.engine_cross_section import CrossSectionOrderCase
    from scripts.benchmark_suite.cross_section import validate_cross_section_sample

    spec = dict(rows=1280000, ordering=name, family="cross-section-order")
    with tempfile.TemporaryDirectory(dir=OUT) as root:
        case = CrossSectionOrderCase(spec, Path(root))
        print("ready", flush=True)
        for line in sys.stdin:
            if line.strip() == "stop":
                case.close()
                return
            row = case.sample()
            validate_cross_section_sample(spec, row)
            print(
                json.dumps(
                    dict(
                        seconds=row["seconds"],
                        rows=spec["rows"],
                        passed=True,
                        digest=row["correctness"]["output_sha256"],
                        batch_rows="single-input",
                        rss_before_bytes=row["rss_before_bytes"],
                        rss_peak_bytes=row["rss_peak_bytes"],
                        source_batches=row["source_batches"],
                    )
                ),
                flush=True,
            )


def worker(arm, name, threads):
    import benchmarks.engine_stream as es
    import calc_flow._native as native
    from benchmarks.engine_comparison import EngineCase
    from benchmarks.report_operator_measure import ReportOperatorCase
    from scripts.benchmark_suite.catalog import engine_cases, report_operator_cases

    lib = Path(os.environ[arm.upper() + "_SITE"]) / "calc_flow/_native.so"
    if Path(native.__file__).resolve() != lib.resolve():
        raise ValueError("wrong installation")
    cpus = [20, 22, 24, 26][:threads]
    if sorted(os.sched_getaffinity(0)) != cpus:
        raise ValueError("worker CPU affinity differs from plan")
    if threads != int(os.environ["TOKIO_WORKER_THREADS"]) or threads not in (1, 4):
        raise ValueError("wrong worker count")
    if name in {"canonical", "disordered"}:
        return order_worker(name)
    if name == "rank":
        spec = next(
            c
            for c in report_operator_cases()
            if c["id"] == "report-operators/64000/calc-flow-stream/cs_rank"
        )
        case = ReportOperatorCase(spec, OUT)
    else:
        spec = next(
            c
            for c in engine_cases(10_000_000)
            if c["id"] == "engines/10000000/calc-flow-stream-1t/cs_mean"
        )
        case = EngineCase(spec, OUT)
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

    with patch.object(es, "_measure_ready_clock", timed):
        for line in sys.stdin:
            if line.strip() == "stop":
                case.close()
                return
            extra.clear()
            print("SAMPLE", line.strip(), file=sys.stderr, flush=True)
            with tempfile.TemporaryDirectory(dir=OUT) as root:
                case.root = Path(root)
                sample = case.sample()
            if (
                not sample["correctness"]["passed"]
                or sample["correctness"]["rows"] != spec["rows"]
            ):
                raise ValueError("invalid result")
            row = dict(
                seconds=sample["seconds"],
                rows=spec["rows"],
                max_abs_error=sample["correctness"].get("max_abs_error"),
                passed=True,
                **extra,
                ready_peak_kib=ready_peak_kib,
                peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            print(json.dumps(row, allow_nan=False), flush=True)


def finish(proc):
    if proc.poll() is None:
        proc.stdin.write("stop\n")
        proc.stdin.flush()
    if proc.wait(timeout=20) != 0:
        raise RuntimeError("worker failed")


@contextmanager
def start_workers(name, threads, rnd, root, script):
    order = ARMS if rnd == 0 else ARMS[::-1]
    with ExitStack() as stack:
        children = {}
        for arm in order:
            log = root / f"{name}-{threads}-{rnd}-{arm}.log"
            env = dict(
                os.environ,
                TOKIO_WORKER_THREADS=str(threads),
                PYTHONPATH=os.environ[arm.upper() + "_SITE"]
                + os.pathsep
                + os.environ["PYTHONPATH"],
            )
            command = [sys.executable, "-P", script, arm, name, str(threads)]
            if threads == 1:
                command = ["taskset", "-c", "20", *command]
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
        yield order, children


def read_sample(proc, log):
    proc.stdin.write("sample\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(log.read_text())
    return json.loads(line)


def run_case(name, threads, root, script=__file__):
    rows = []
    reference = None
    for rnd in range(ROUNDS):
        with start_workers(name, threads, rnd, root, script) as (order, children):
            for pair in range(SAMPLES + 1):
                for position, arm in enumerate(
                    order if pair == 0 or pair % 2 else order[::-1]
                ):
                    sample = read_sample(*children[arm])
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


def run(name):
    if sorted(os.sched_getaffinity(0)) != [20, 22, 24, 26]:
        raise ValueError("CPU affinity differs from plan")
    threads = 1 if name in {"main", "release"} else 4
    start = time.monotonic()
    with (OUT / "samples.csv").open("x", newline="") as f:
        rows = run_case(name, threads, OUT)
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(name, threads, len(rows), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    OUT = Path(os.environ["CASE_OUT"])
    if len(sys.argv) == 4:
        worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) == 1:
        run(os.environ["CASE"])
    else:
        raise SystemExit("usage: measure.py")
