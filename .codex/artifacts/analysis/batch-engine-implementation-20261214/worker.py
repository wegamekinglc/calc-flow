"""One process per timing round or per cold RSS observation on Linux."""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from benchmarks.engine_comparison import EngineCase
from calc_flow import Runtime, _native
from scripts.benchmark_suite.catalog import engine_cases, worker_thread_count


def digest(tables, sort=False):
    hasher = hashlib.sha256()
    for table in tables:
        table.validate(full=True)
        hasher.update(table.schema.serialize())
        if sort:
            table = table.sort_by("sequence")
        for col in table.columns:
            # Canonicalize chunk boundaries, offsets and bytes under nulls.
            array = col.combine_chunks()
            hasher.update(pc.is_valid(array).buffers()[1])
            if array.null_count:
                array = pc.fill_null(array, 0.0)
            for buf in array.buffers()[1:]:
                if buf is not None:
                    hasher.update(buf)
    return hasher.hexdigest()


def rss():
    values = Path("/proc/self/status").read_text().splitlines()
    return {
        row.partition(":")[0]: int(row.split()[1]) * 1024
        for row in values
        if row.startswith(("VmRSS:", "VmHWM:", "VmSwap:"))
    }


def prepare(name, rows, threads):
    if name == "sce14":
        from benchmarks.symbolic_support import quote_workload, utc_event_time_batch
        from benchmarks.test_symbolic_baseline import _sce14_programs

        a, b, shared = _sce14_programs()
        runtime = Runtime()
        plan = shared.compile_batch(runtime)
        data = quote_workload(rows=rows)
        assert data.rows == rows and data.entities == 64 and data.industries == 8
        inputs = {"input": utc_event_time_batch(data.batch)}
        references = []

        def check(tables):
            if not references:
                for program in (a, b):
                    out = program.compile_batch(runtime).execute(inputs)
                    references.append(out.outputs["output"].to_pyarrow())
            for table, expected in zip(tables, references, strict=True):
                assert table.equals(expected, check_metadata=True)
                assert table.num_rows == rows
            return {"passed": True, "rows": 2 * rows, "reference_plans": 2}

        return plan, inputs, (("first.output", "second.output"), check), None

    backend = "calc-flow-sql-1t" if threads == 1 else "calc-flow-sql"
    config = next(
        c
        for c in engine_cases(1_000_000)
        if c["id"] == f"engines/1000000/{backend}/{name}"
    )
    assert worker_thread_count(config) == threads
    case = EngineCase(
        dict(config, id=f"batch/{rows}/{backend}/{name}", rows=rows), Path.cwd()
    )
    ctx = inspect.getclosurevars(case.calculate).nonlocals
    return (
        ctx["plan"],
        ctx["inputs"],
        (("output",), lambda t: case.validate(t[0])),
        case,
    )


def sample(plan, inputs, output, name, mode):
    names, check = output
    memory = mode == "memory"
    if memory:
        gc.collect()
        Path("/proc/self/clear_refs").write_text("5")
        before = rss()
    cpu = time.process_time_ns()
    start = time.perf_counter_ns()
    result = plan.execute(inputs)
    outputs = result.outputs
    tables = tuple(outputs[k].to_pyarrow() for k in names)
    wall = time.perf_counter_ns() - start
    elapsed_cpu = time.process_time_ns() - cpu
    if memory:
        held = rss()
        assert held["VmHWM"] >= before["VmRSS"] and not held["VmSwap"]
    info = {}
    if mode == "warmup":
        info = {
            "plans": [m["physical_plan"] for m in result.datafusion_metrics],
            "node_timings": result.node_timings,
        }
    if memory:
        # Keep validation out of the recorded peak. Spool without sorting, release
        # native results and reopen the exact same output for the full oracle.
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as scratch:
            paths = [str(Path(scratch) / f"{i}.arrow") for i in range(len(tables))]
            for path, table in zip(paths, tables, strict=True):
                with pa.ipc.new_file(path, table.schema) as writer:
                    writer.write_table(table)
            del writer, table, outputs, result, tables
            released = rss()
            info.update(
                before=before["VmRSS"],
                peak=held["VmHWM"],
                held=held["VmRSS"],
                released=released["VmRSS"],
                growth=held["VmHWM"] - before["VmRSS"],
            )
            tables = tuple(pa.ipc.open_file(path).read_all() for path in paths)
    else:
        info.update(wall_ns=wall, cpu_ns=elapsed_cpu)
    info["output"] = digest(tables, name in ("average", "sma20"))
    info["check"] = check(tables)
    assert info["check"]["passed"]
    return info


def main():
    name, rows, threads, mode = sys.argv[1:]
    threads = int(threads)
    module = Path(_native.__file__).resolve()
    assert module == Path(os.environ["BATCH_NATIVE"])
    with module.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    assert sha == os.environ["BATCH_SHA"]
    assert sorted(os.sched_getaffinity(0)) == [2, 4, 6, 8][:threads]
    assert int(os.environ["TOKIO_WORKER_THREADS"]) == threads
    plan, inputs, output, case = prepare(name, int(rows), threads)
    try:
        identity = dict(
            sha=sha,
            arrow=pa.__version__,
            numpy=np.__version__,
            python=sys.version,
            affinity=sorted(os.sched_getaffinity(0)),
        )

        def run(phase):
            return sample(plan, inputs, output, name, phase)

        first = run("memory" if mode == "memory" else "warmup")
        identity["input"] = digest(tuple(v.to_pyarrow() for v in inputs.values()))
        print(json.dumps(dict(identity=identity, sample=first)), flush=True)
        if mode == "memory":
            return
        for command in sys.stdin:
            assert command.strip() == "sample"
            obs = run("timing")
            obs["released"] = rss()["VmRSS"]
            print(json.dumps(obs), flush=True)
    finally:
        if case is not None:
            case.close()


if __name__ == "__main__":
    main()
