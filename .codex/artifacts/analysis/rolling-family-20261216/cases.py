"""Fixed Rolling family inputs and ordered output checks for the paired comparison."""

from __future__ import annotations

# threads, rows, entities, ticks per batch, launched lanes, parallel rows
CASES = {
    "sum20": (2, 262144, 64, 4096, 2, 262080),
    "stddev20": (4, 524288, 64, 8192, 4, 524224),
    "macd_12_26": (2, 16384, 64, 256, 2, 16384),
    "multi": (4, 524288, 64, 8192, 4, 524224),
    "3000-stocks": (2, 762000, 3000, 10, 50, 750000),
}


def workload(name, *, shape=None):
    import numpy as np

    from benchmarks import report_operator_comparison as report
    from benchmarks.engine_stream import stream_events
    from benchmarks.report_operator_inputs import columns
    from benchmarks.report_operator_oracles import oracle
    from calc_flow import Program, rows, table_input, ts

    count, entities, ticks = shape or CASES[name][1:4]
    data = columns(count, entities)
    table = report._table(data)
    events = stream_events(table, entities, batch_rows=entities * ticks)
    if name != "multi":
        key = "macd_12_26" if name == "3000-stocks" else name
        program = report._program(table, key).for_mode("stream")
        return program, events, {"value": oracle(key, data, entities)}

    source = table_input(
        "input",
        schema=table.schema,
        entity_by=("symbol",),
        event_time="event_time",
        sequence_by=("sequence",),
    )
    x = source["x"]
    means = {f"ma{n}": ts.mean(x, window=rows(n)) for n in (5, 20, 60)}
    output = source.select("sequence", **means, stddev20=ts.stddev(x, window=rows(20)))
    program = Program(
        "multi", mode="stream", inputs=(source,), outputs=(("result", output),)
    )
    values = data["x"].reshape(-1, entities)
    expected = {
        f"ma{n}": np.stack(
            [values[max(0, j - n) : j].mean(axis=0) for j in range(1, len(values) + 1)]
        ).ravel()
        for n in (5, 20, 60)
    }
    return program, events, {**expected, "stddev20": oracle("stddev20", data, entities)}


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
    arm_work = (lanes, parallel) if arm == "candidate" else (0, 0)
    batch = entities * ticks
    if (int(sample["rolling_lanes"]), int(sample["parallel_rows"])) != arm_work:
        raise ValueError(f"wrong dispatch {name} {arm} {sample}")
    if (
        int(sample["rows"]) != count
        or int(sample["batches"]) != (count + batch - 1) // batch
    ):
        raise ValueError(f"wrong deliveries {name} {arm} {sample}")
