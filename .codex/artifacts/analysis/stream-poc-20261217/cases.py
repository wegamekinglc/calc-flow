"""Fixed Rolling family inputs and ordered output checks for the paired comparison."""

from __future__ import annotations

# threads, rows, entities, ticks per batch, launched lanes, parallel rows
CASES = {
    "variance20-1": (1, 524288, 64, 8192, 0, 0),
    "variance20-2": (2, 524288, 64, 8192, 2, 524224),
    "variance20-4": (4, 524288, 64, 8192, 4, 524224),
    "variance20-risk": (2, 262144, 64, 4096, 2, 262080),
    "ma20-2": (2, 262144, 64, 4096, 2, 262080),
    "multi-1": (1, 524288, 64, 8192, 0, 0),
    "multi-2": (2, 524288, 64, 8192, 2, 524224),
    "multi-4": (4, 524288, 64, 8192, 4, 524224),
    "correlation20-1": (1, 64000, 64, 100, 0, 0),
    "correlation20-2": (2, 64000, 64, 100, 0, 0),
    "correlation20-4": (4, 64000, 64, 100, 0, 0),
    "covariance20-4": (4, 64000, 64, 100, 0, 0),
    "rank20-1": (1, 64000, 64, 100, 0, 0),
    "rank20-2": (2, 64000, 64, 100, 0, 0),
    "rank20-4": (4, 64000, 64, 100, 0, 0),
    "quantile20-4": (4, 64000, 64, 100, 0, 0),
}


def covariance_reference(data, entities):
    import numpy as np

    x, y = (data[k].reshape(-1, entities) for k in ("x", "y"))
    result = np.full_like(x, np.nan)
    for end in range(2, len(x) + 1):
        start = max(0, end - 20)
        left = x[start:end]
        right = y[start:end]
        products = (left - left.mean(axis=0)) * (right - right.mean(axis=0))
        result[end - 1] = products.sum(axis=0) / (end - start - 1)
    return result.ravel()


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
    key = name.split("-")[0]
    if key not in ("multi", "covariance20"):
        program = report._program(table, key).for_mode("stream")
        expected = oracle(key, data, entities)
        if key == "rank20":
            expected = expected.astype(np.uint64)
        if key in ("correlation20", "quantile20"):
            expected = np.ma.masked_invalid(expected)
        return program, events, {"value": expected}

    source = table_input(
        "input",
        schema=table.schema,
        entity_by=("symbol",),
        event_time="event_time",
        sequence_by=("sequence",),
    )
    x = source["x"]
    if key == "covariance20":
        value = ts.covariance(x, source["y"], window=rows(20))
        output = source.select("sequence", value=value)
        program = Program(
            key, mode="stream", inputs=(source,), outputs=(("result", output),)
        )
        return (
            program,
            events,
            {"value": np.ma.masked_invalid(covariance_reference(data, entities))},
        )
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
        if table[key].type != pa.from_numpy_dtype(ref.dtype):
            raise ValueError(table.schema)
        values = table[key].to_numpy()
        np.testing.assert_array_equal(
            table[key].is_null().to_numpy(), np.ma.getmaskarray(ref)
        )
        ref = np.ma.getdata(ref)
        if ref.dtype.kind != "f":
            np.testing.assert_array_equal(values, ref)
            errors.append(0)
            continue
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
