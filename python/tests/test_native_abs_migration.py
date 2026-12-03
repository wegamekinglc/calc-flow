from __future__ import annotations

import asyncio
import runpy
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pytest

import calc_flow as cf

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "03_registered_udf.py"


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch):
    def reject_registration(*args: object, **kwargs: object) -> None:
        pytest.fail("native abs attempted to register a Python scalar UDF")

    monkeypatch.setattr(cf.Runtime, "register_scalar_udf", reject_registration)
    return runpy.run_path(str(EXAMPLE))


def test_native_abs_cli_does_not_register_a_python_udf(
    example, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", [str(EXAMPLE), "--native"])

    example["main"]()

    assert "native abs: [100, None, 0, 250]" in capsys.readouterr().out


def test_native_abs_stream_matches_arrow_checked_for_nullable_int64(example) -> None:
    maximum = 2**63 - 1
    batches = tuple(
        pa.table({"amount": pa.array(values, type=pa.int64())})
        for values in ([-maximum, None, 0], [maximum, -42, 1])
    )
    expected = pa.table(
        {"magnitude": pc.abs_checked(pa.concat_tables(batches)["amount"])}
    )

    async def collect() -> list[pa.Table]:
        async with example["native_abs_stream"](batches) as results:
            return [table async for table in results]

    assert pa.concat_tables(asyncio.run(collect())).equals(expected)


def test_native_abs_stream_rejects_int64_min_like_arrow_checked(example) -> None:
    values = pa.array([None, -(2**63), 1], type=pa.int64())
    with pytest.raises(pa.ArrowInvalid, match="overflow"):
        pc.abs_checked(values)

    async def collect() -> None:
        async with example["native_abs_stream"](
            (pa.table({"amount": values}),)
        ) as results:
            async for table in results:
                pytest.fail(f"native abs emitted an overflowing batch: {table}")

    with pytest.raises(cf.StreamingRuntimeError) as caught:
        asyncio.run(collect())
    assert caught.value.category == "operator"
