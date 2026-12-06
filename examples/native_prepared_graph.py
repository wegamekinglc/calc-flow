"""Bind one Arrow buffer to a reusable array graph with typed outputs."""

from __future__ import annotations

import pyarrow as pa

import calc_flow as cf
from calc_flow import array as cfa


def main() -> None:
    runtime = cf.Runtime()
    cfa.register_native(runtime)
    close = cf.array_input("close", dtype="float64", shape=(None,))
    bands = cfa.ta.bbands(close, time_period=2)
    indices = cfa.ta.minmaxindex(close, time_period=2)
    program = cf.Program(
        "bands_and_indices",
        mode="batch",
        outputs={
            "close": close,
            "middle": bands.real_middle_band,
            "max_index": indices.max_idx,
        },
    )
    plan = program.prepare_arrays(runtime=runtime)

    for prices, expected_middle, expected_indices in (
        ([9.0, 11.0, 10.0], [None, 10.0, 10.5], [None, 1, 1]),
        ([4.0, 2.0, 7.0], [None, 3.0, 4.5], [None, 0, 2]),
    ):
        arrow = pa.array(prices, type=pa.float64())
        result = plan.run({"close": cfa.asarray(arrow, copy=False)})
        outputs = {name: owner.to_arrow() for name, owner in result.items()}
        if outputs["close"].buffers()[1].address != arrow.buffers()[1].address:
            raise ValueError("the input value buffer was copied")
        if not outputs["middle"].equals(pa.array(expected_middle, type=pa.float64())):
            raise ValueError("unexpected middle band")
        if not outputs["max_index"].equals(pa.array(expected_indices, type=pa.int32())):
            raise ValueError("unexpected maximum index")
        print({name: output.to_pylist() for name, output in outputs.items()})


if __name__ == "__main__":
    main()
