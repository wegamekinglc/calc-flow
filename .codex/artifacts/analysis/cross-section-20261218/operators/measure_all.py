"""24 fixed single-operator cases using the paired cross-section driver."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from implementation.measure import fingerprint, observe, run_case

from benchmarks.report_operator_cases import CROSS_SECTION
from scripts.benchmark_suite.catalog import report_operator_cases
from scripts.benchmark_suite.issue406_measurement import (
    PhaseClock,
    validate_cpu_evidence,
)
from scripts.benchmark_suite.measure import (
    validate_report_operator_sample,
    validate_sample,
)
from scripts.benchmark_suite.report import ROUNDS, SAMPLES

OPERATORS = (
    "mean",
    "demean",
    "zscore",
    "mean_fill",
    "residual",
    "rank",
    "percentile",
    "top16",
    "bottom16",
    "top_quantile25",
    "bottom_quantile25",
    "winsorize",
)
CPUS = [20, 22, 24, 26]


def specification(name):
    mode, operator = name.split("-", 1)
    scenario = "cs_" + operator
    template = "cs_mean" if operator == "winsorize" else scenario
    spec = next(
        c
        for c in report_operator_cases()
        if c["id"] == f"report-operators/64000/calc-flow-{mode}/{template}"
    )
    if (spec["entities"], spec["chunk_ticks"]) != (64, 100):
        raise ValueError("report inputs differ from plan")
    return {
        **spec,
        "scenario": scenario,
        "id": spec["id"].removesuffix(template) + scenario,
    }


def winsor_program(table, name):
    from calc_flow import Program, cs, exact_time, table_input

    if name != "cs_winsorize":
        raise ValueError(name)
    source = table_input(
        "input",
        schema=table.schema,
        entity_by=("symbol",),
        event_time="event_time",
        sequence_by=("sequence",),
    )
    value = cs.winsorize(
        source["x"], group=exact_time(source["event_time"]), lower=0.05, upper=0.95
    )
    return Program(
        "report-operator",
        mode="batch",
        inputs=(source,),
        outputs=(("result", source.select("sequence", value=value)),),
    )


def winsor_oracle(name, data, entities):
    import numpy as np

    if name != "cs_winsorize":
        raise ValueError(name)
    values = data["x"].reshape(-1, entities)
    low, high = np.quantile(
        values, [0.05, 0.95], axis=1, keepdims=True, method="linear"
    )
    return np.clip(values, low, high).ravel()


def prepare(spec, folder):
    import benchmarks.report_operator_comparison as native_cases
    from benchmarks.report_operator_measure import ReportOperatorCase

    # Supply the missing declaration and independent oracle during setup only.
    if spec["scenario"] == "cs_winsorize":
        with (
            patch.object(native_cases, "_program", winsor_program),
            patch.object(native_cases, "oracle", winsor_oracle),
        ):
            return ReportOperatorCase(spec, folder)
    return ReportOperatorCase(spec, folder)


def check_worker(arm, threads):
    import calc_flow._native as native

    site = Path(os.environ[arm.upper() + "_SITE"])
    if Path(native.__file__).resolve() != (site / "calc_flow/_native.so").resolve():
        raise ValueError("wrong native installation")
    if (
        sorted(os.sched_getaffinity(0)) != CPUS
        or threads != 4
        or int(os.environ["TOKIO_WORKER_THREADS"]) != threads
    ):
        raise ValueError("unexpected worker CPU settings")


def worker(arm, name, threads, folder):
    import numpy as np

    import benchmarks.engine_stream as es

    check_worker(arm, threads)
    spec = specification(name)
    evidence = {}
    with ExitStack() as stack:
        case = prepare(spec, folder)
        stack.callback(case.close)
        validate = case.native.validate
        batch = case.native.batch
        ready = es._measure_ready_clock
        sequence = np.arange(spec["rows"], dtype=np.uint64)

        def checked(table):
            result = validate(table)
            np.testing.assert_array_equal(table["sequence"].to_numpy(), sequence)
            if table["value"].null_count or not np.isfinite(result).all():
                raise ValueError("unexpected missing or non-finite result")
            # Hash decoded values separately from Arrow's schema and chunk layout.
            digest = hashlib.sha256(str(table["value"].type).encode())
            digest.update(table["sequence"].to_numpy().tobytes())
            digest.update(table["value"].to_numpy(zero_copy_only=False).tobytes())
            evidence.update(digest=fingerprint(table), values=digest.hexdigest())
            return result

        def record_cpu(cpu):
            validate_cpu_evidence(cpu, threads=threads, budget=float(threads))
            evidence.update(
                cpu_seconds=cpu["process_cpu_seconds"], clock_wall=cpu["wall_seconds"]
            )

        def timed_batch():
            clock = PhaseClock("processing")
            table, seconds = batch()
            record_cpu(clock.finish())
            evidence.update(
                batch_rows="|".join(str(b.num_rows) for b in table.to_batches())
            )
            return table, seconds

        async def timed_stream(bindings, **kwargs):
            result = await ready(bindings, phase_clock=PhaseClock, **kwargs)
            record_cpu(result[2]["cpu_evidence"])
            evidence.update(
                batch_rows="|".join(str(t.num_rows) for t in bindings.sink.tables),
                **observe(bindings.job.status()),
            )
            return result

        stack.enter_context(patch.object(case.native, "validate", checked))
        if case.loop is None:
            stack.enter_context(patch.object(case.native, "batch", timed_batch))
        else:
            stack.enter_context(patch.object(es, "_measure_ready_clock", timed_stream))
        print("ready", flush=True)
        for line in sys.stdin:
            if line.strip() == "stop":
                return
            evidence.clear()
            sample = case.sample()
            seconds = validate_sample(sample)
            validate_report_operator_sample(spec, sample)
            row = dict(
                seconds=seconds,
                rows=sample["correctness"]["rows"],
                passed=True,
                peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **evidence,
            )
            print(json.dumps(row, allow_nan=False), flush=True)


def run(folder):
    if set(CROSS_SECTION) != {"cs_" + op for op in OPERATORS[:-1]} or (
        ROUNDS,
        SAMPLES,
    ) != (2, 10):
        raise ValueError("catalog or paired sample counts differ from plan")
    fields = (
        "case",
        "threads",
        "round",
        "pair",
        "position",
        "arm",
        "seconds",
        "rows",
        "passed",
        "cpu_seconds",
        "clock_wall",
        "peak_process_kib",
        "operator_us",
        "wm_us",
        "sink_us",
        "blocked_us",
        "batch_rows",
        "digest",
        "values",
    )
    with (folder / "samples.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        for operator in OPERATORS:
            hashes = set()
            for mode in ("batch", "stream"):
                name = f"{mode}-{operator}"
                rows = run_case(name, 4, folder, __file__)
                hashes.update(row["values"] for row in rows)
                if len(hashes) != 1:
                    raise ValueError(
                        f"{operator}: decoded output differs across modes or versions"
                    )
                writer.writerows(rows)
                file.flush()
                print(f"{name} {len(rows)} samples checked", flush=True)


if __name__ == "__main__":
    root = Path(os.environ["CS_RESULTS"])
    if len(sys.argv) == 4:
        with TemporaryDirectory(dir=root) as temp:
            worker(sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(temp))
    elif len(sys.argv) == 1:
        run(root)
    else:
        raise SystemExit("usage: measure_all.py")
