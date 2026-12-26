"""The five batch projections for this PR, for the isolated suite worker."""

from __future__ import annotations

import resource
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import pyarrow as pa

import calc_flow as cf
from benchmarks import engine_comparison as engines
from benchmarks.report_operator_inputs import columns
from benchmarks.symbolic_support import quote_workload
from benchmarks.test_batch_expression_parity import (
    prepare_batch_case,
    validate_batch_output,
)
from benchmarks.test_symbolic_baseline import (
    _ROW_LOCAL_PAIR_PROJECTIONS,
    _ROW_LOCAL_PAIR_QUERY,
)
from calc_flow import _native
from scripts.benchmark_suite.catalog import THREADS


def stage_plan(table):
    first = ["sequence", "x", "y", "unit", "positive", "positive+unit AS den"]
    mid = [
        "sequence",
        "x",
        "positive",
        "den",
        "((((y-unit)-(x-y))/(x-unit)*positive)-0.25)/den AS score",
    ]
    last = [
        "sequence",
        "score",
        "score*positive AS notional",
        "(score+x)/den AS adjusted",
    ]
    plan = (
        cf.PipelineBuilder("shared-poc")
        .with_datafusion_config(
            target_partitions=THREADS, batch_size=8192, collect_diagnostics=False
        )
        .expression("first", "", select=first)
        .expression("middle", "", select=mid)
        .expression("last", "", select=last)
        .connect("first", "middle")
        .connect("middle", "last")
        .compile_batch()
    )
    (src,) = plan.external_inputs
    (dst,) = plan.external_outputs
    inputs = {src: cf.Batch.from_pyarrow(table)}
    return lambda: plan.execute(inputs).outputs[dst].to_pyarrow()


def build_outputs(source):
    x, y, low, volume = (source[key] for key in ("x", "y", "unit", "positive"))
    return source.select(
        "sequence",
        flow=((y - low) - (x - y)) / (x - low) * volume,
        typical=(x + low + y) / 3.0 * volume,
        weighted=(y * 2.0 + x + low) / 4.0,
    )


def reference(table):
    x, y, low, v = [table[k].to_numpy() for k in ("x", "y", "unit", "positive")]
    score = (((y - low) - (x - y)) / (x - low) * v - 0.25) / (v + low)
    result = table.select(["sequence"])
    for name, values in (
        ("score", score),
        ("notional", score * v),
        ("adjusted", (score + x) / (v + low)),
    ):
        result = result.append_column(name, pa.array(values))
    return result


def compiled(table, expressions):
    plan = (
        cf.PipelineBuilder("jit-batch")
        .with_datafusion_config(
            target_partitions=THREADS, batch_size=8192, collect_diagnostics=False
        )
        .expression("project", "", select=["sequence", *expressions])
        .compile_batch()
    )
    inputs = {"input": cf.Batch.from_pyarrow(table)}
    return lambda: plan.execute(inputs).outputs["output"].to_pyarrow()


def prepare(api, rows):
    if api == "short":
        data = engines.workload(rows)
        return prepare_batch_case(
            data, "projection", "native"
        ), engines.expected_output(data, "projection")
    if api == "sce05":
        batch = quote_workload(rows).batch
        control = (
            cf.PipelineBuilder("control")
            .sql("sql", _ROW_LOCAL_PAIR_QUERY)
            .compile_batch()
        )
        expected = control.execute({"input": batch}).outputs["output"].to_pyarrow()
        return compiled(batch.to_pyarrow(), _ROW_LOCAL_PAIR_PROJECTIONS), expected

    data = columns(rows, 64)
    table = pa.table({k: data[k] for k in ("sequence", "x", "y", "unit", "positive")})
    del data
    if api == "chain":
        return stage_plan(table), reference(table)
    x, y, low, v = (table[k].to_numpy() for k in ("x", "y", "unit", "positive"))
    expected = pa.table(
        dict(
            sequence=table["sequence"],
            flow=((y - low) - (x - y)) / (x - low) * v,
            typical=(x + low + y) / 3.0 * v,
            weighted=(y * 2.0 + x + low) / 4.0,
        )
    )
    if api == "compute":
        runtime = cf.Runtime()
        return lambda: cf.compute(table, build_outputs, runtime=runtime), expected
    expressions = [
        "((y-unit)-(x-y))/(x-unit)*positive AS flow",
        "(x+unit+y)/3.0*positive AS typical",
        "(y*2.0+x+unit)/4.0 AS weighted",
    ]
    return compiled(table, expressions), expected


def verify(table, expected):
    if not table.schema.equals(expected.schema) or table.num_rows != expected.num_rows:
        raise ValueError(
            f"output schema or size mismatch: {table.schema} vs {expected.schema}"
        )
    if not table["sequence"].equals(expected["sequence"]):
        raise ValueError("order mismatch")
    for name in table.column_names[1:]:
        wanted = expected[name].to_numpy().view(np.uint64)
        start = 0
        for block in table[name].chunks:
            if block.null_count or not np.array_equal(
                block.to_numpy().view(np.uint64), wanted[start : start + len(block)]
            ):
                raise ValueError(f"incorrect bits at {name}, starting at {start}")
            start += len(block)
    return {"passed": True, "rows": table.num_rows, "bitwise": True}


def validate(api, table, expected):
    if (
        table.num_rows != expected.num_rows
        or table.column_names != expected.column_names
    ):
        raise ValueError("output shape mismatch")
    if not table["sequence"].equals(expected["sequence"]):
        raise ValueError("output order mismatch")
    if api == "short":
        validate_batch_output(table, expected)
    elif api == "sce05":
        for name in table.column_names[1:]:
            a, b = table[name], expected[name]
            if a.type != b.type or a.null_count or b.null_count:
                raise ValueError(f"unexpected type or null for {name}")
            target = b.to_numpy()
            offset = 0
            for block in a.chunks:
                end = offset + len(block)
                if not np.allclose(
                    block.to_numpy(), target[offset:end], rtol=1e-10, atol=1e-10
                ):
                    raise ValueError(f"incorrect {name} at {offset}")
                offset = end
    else:
        return verify(table, expected)
    return {"passed": True, "rows": table.num_rows}


class Study:
    def __init__(self, case):
        self.mode = Path(_native.__file__).parents[1].name
        self.api = case["api"]
        self.execute, self.expected = prepare(self.api, case["rows"])
        if self.expected.num_rows != case["rows"]:
            raise ValueError("unexpected fixture size")
        self.first = None

    def sample(self):
        cpu = process_time_ns()
        start = perf_counter_ns()
        table = self.execute()
        elapsed = perf_counter_ns() - start
        cpu = process_time_ns() - cpu
        result = dict(
            seconds=elapsed / 1e9,
            cpu_ns=cpu,
            mode=self.mode,
            chunks=table.column(1).num_chunks,
            correctness=validate(self.api, table, self.expected),
            major_faults=resource.getrusage(resource.RUSAGE_SELF).ru_majflt,
        )
        if self.first is None:
            self.first = result.copy()
        return result

    def finish(self):
        return {"state": "completed", "warmup": self.first}

    def close(self):
        pass
