"""Register a trusted Python scalar UDF or stream a built-in Int64 abs."""

from __future__ import annotations

import argparse
import asyncio

import pyarrow as pa
import pyarrow.compute as pc

from calc_flow import (
    Batch,
    PipelineBuilder,
    Runtime,
    StreamInput,
    StreamResults,
    table_input,
)

AMOUNT_SCHEMA = pa.schema([("amount", pa.int64())])


def run_registered_udf() -> None:
    runtime = Runtime()

    def double_amount(amount: pa.Array) -> pa.Array:
        return pc.multiply(amount, 2)

    runtime.register_scalar_udf(
        provider="python",
        name="double_amount",
        version="1",
        input_types=("int64",),
        return_type="int64",
        volatility="immutable",
        function=double_amount,
    )

    plan = (
        PipelineBuilder("registered-udf")
        .expression(
            "calculate",
            "total = double_amount(amount)",
            udfs=(("python", "double_amount", "1"),),
        )
        .compile_batch(runtime)
    )
    run = plan.execute(
        {
            "input": Batch.from_pyarrow(
                pa.table({"amount": pa.array([100, 250, 400], type=pa.int64())})
            )
        }
    )

    print("registered catalog:", runtime.catalog())
    output = run.outputs["output"].to_pyarrow()
    if output["total"].to_pylist() != [200, 500, 800]:
        raise RuntimeError(f"unexpected UDF totals: {output.to_pylist()}")
    print("result:", output.to_pylist())


def native_abs_stream(batches: StreamInput) -> StreamResults[pa.Table]:
    amounts = table_input("amounts", schema=AMOUNT_SCHEMA)
    magnitudes = amounts.sql("SELECT abs(amount) AS magnitude FROM input")
    return magnitudes.stream({"amounts": batches})


async def run_native_abs() -> None:
    batches = (
        pa.table({"amount": [-100, None]}, schema=AMOUNT_SCHEMA),
        pa.table({"amount": [0, 250]}, schema=AMOUNT_SCHEMA),
    )
    magnitudes = []
    async with native_abs_stream(batches) as results:
        async for table in results:
            magnitudes.extend(table["magnitude"].to_pylist())
    if magnitudes != [100, None, 0, 250]:
        raise RuntimeError(f"unexpected native abs result: {magnitudes}")
    print(f"native abs: {magnitudes}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", action="store_true", help="stream checked Int64 abs with DataFusion"
    )
    if parser.parse_args().native:
        asyncio.run(run_native_abs())
    else:
        run_registered_udf()


if __name__ == "__main__":
    main()
