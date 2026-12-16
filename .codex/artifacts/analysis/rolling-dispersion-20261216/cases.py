"""Fixed Rolling family inputs and ordered output checks for the paired comparison."""

from __future__ import annotations

# threads, rows, entities, ticks per batch, launched lanes, parallel rows
CASES = {
    "variance20": (4, 64000, 64, 100, 0, 0),
    "variance20-2": (2, 64000, 64, 100, 0, 0),
    "stddev20": (4, 64000, 64, 100, 0, 0),
    "ma20": (4, 64000, 64, 100, 0, 0),
    "variance20-large": (2, 262144, 64, 4096, 2, 262080),
}


def workload(name, *, shape=None):
    from benchmarks import report_operator_comparison as report
    from benchmarks.engine_stream import stream_events
    from benchmarks.report_operator_inputs import columns
    from benchmarks.report_operator_oracles import oracle

    count, entities, ticks = shape or CASES[name][1:4]
    data = columns(count, entities)
    table = report._table(data)
    events = stream_events(table, entities, batch_rows=entities * ticks)
    key = name.split("-")[0]
    program = report._program(table, key).for_mode("stream")
    return program, events, {"value": oracle(key, data, entities)}


def validate(table, expected):
    import numpy as np
    import pyarrow as pa

    if (
        table.column_names != ["sequence", *expected]
        or table["sequence"].type != pa.uint64()
    ):
        raise ValueError(table.schema)
    np.testing.assert_array_equal(
        table["sequence"].to_numpy(), np.arange(table.num_rows, dtype=np.uint64)
    )
    errors = []
    for key, ref in expected.items():
        if table[key].type != pa.float64():
            raise ValueError(table.schema)
        values = table[key].to_numpy()
        if table[key].null_count:
            raise ValueError(f"unexpected nulls in {key}")
        np.testing.assert_allclose(values, ref, rtol=1e-7, atol=1e-8, equal_nan=True)
        errors.append(float(np.nanmax(np.abs(ref - values))))
    return max(errors)


def verify_dispatch(name, arm, sample):
    _, count, entities, ticks, lanes, parallel = CASES[name]
    arm_work = (lanes, parallel)
    batch = entities * ticks
    if (int(sample["rolling_lanes"]), int(sample["parallel_rows"])) != arm_work:
        raise ValueError(f"wrong dispatch {name} {arm} {sample}")
    if (
        int(sample["rows"]) != count
        or int(sample["batches"]) != (count + batch - 1) // batch
    ):
        raise ValueError(f"wrong deliveries {name} {arm} {sample}")
