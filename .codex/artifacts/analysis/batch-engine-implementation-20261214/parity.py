"""Differential correctness checks for the two finite SQL rewrites."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pyarrow as pa

from benchmarks.engine_comparison import sql_query
from calc_flow import Batch, PipelineBuilder, _native


def batch(rows):
    schema = pa.schema(
        [
            ("event_time", pa.timestamp("us", tz="UTC")),
            ("sequence", pa.uint64()),
            ("symbol", pa.string()),
            ("price", pa.float64()),
        ]
    )
    table = pa.Table.from_pylist(
        [dict(zip(schema.names, row, strict=True)) for row in rows], schema=schema
    )
    return Batch.from_pyarrow(
        pa.Table.from_batches(table.to_batches(max_chunksize=13), schema=schema)
    )


def run():
    rng = random.Random(591)
    left = [
        (i // 7, i, rng.choice(["alpha", "β", "x", "zz"]), rng.uniform(-1e5, 1e5))
        for i in range(1001)
    ]
    right = [
        (
            i // 15,
            rng.choice([None, i % 11, 3]),
            rng.choice(["alpha", "zz", "β", None]),
            rng.choice([None, float(i)]),
        )
        for i in range(1654)
    ]
    source = batch(left)
    plans = {
        scenario: PipelineBuilder("parity")
        .with_datafusion_config(target_partitions=4, batch_size=19)
        .sql(
            "query",
            sql_query(scenario),
            aliases=("input", "reference") if scenario == "asof_join" else ("input",),
        )
        .compile_batch()
        for scenario in ("asof_join", "average")
    }
    cases = {}

    def check(name, scenario, data, ref=None, eligible=True):
        args = {"input": data}
        if ref is not None:
            args["reference"] = ref
        result = plans[scenario].execute(args)
        plan = result.datafusion_metrics[0]["physical_plan"]
        assert ("CalcFlowOrdered" in plan) == (candidate and eligible), (name, plan)
        out = result.outputs["output"].to_pyarrow()
        out.validate(full=True)
        if scenario == "average":
            out = out.sort_by("sequence")
        else:
            assert out["sequence"].equals(data.to_pyarrow()["sequence"])
        values = [None if x is None else x.hex() for x in out["value"].to_pylist()]
        payload = [str(out.schema), out["sequence"].to_pylist(), values]
        cases[name] = dict(
            rows=out.num_rows,
            eligible=eligible,
            sha256=hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
        )

    check("many_blocks", "asof_join", source, batch(right))
    check(
        "null_left_key",
        "asof_join",
        batch([(0, 0, None, 1.0), *left[1:]]),
        batch(right),
    )
    check(
        "unaligned_times",
        "asof_join",
        source,
        batch([(i * 3, j, k, p) for i, j, k, p in right]),
    )
    check("reverse_right", "asof_join", source, batch(right[::-1]), False)
    check(
        "null_time",
        "asof_join",
        source,
        batch([(None, 3, "alpha", 3.0), *right]),
        False,
    )
    check(
        "first_on_equal_sequence",
        "asof_join",
        source,
        batch([(0, 1, "zz", 1.0), (0, 1, "zz", 2.0)]),
    )
    check("decimal_prefix", "average", source)
    check(
        "late_disorder", "average", batch(left[:-2] + left[-2:][::-1]), eligible=False
    )
    check(
        "nan",
        "average",
        batch([*left[:-1], (150, 1000, "zz", float("nan"))]),
        eligible=False,
    )
    check(
        "null_price",
        "average",
        batch([*left[:-1], (150, 1000, "alpha", None)]),
        eligible=False,
    )
    check(
        "changed_data_same_plan",
        "average",
        batch([(i, j, k, -p) for i, j, k, p in left]),
    )
    return cases


if __name__ == "__main__":
    module = Path(_native.__file__).resolve()
    candidate = module.parents[1].name == "candidate"
    assert module.parents[1].name in ("base", "candidate")
    with module.open("rb") as binary:
        print(
            json.dumps(
                dict(
                    sha256=hashlib.file_digest(binary, "sha256").hexdigest(),
                    cases=run(),
                ),
                indent=2,
            )
        )
