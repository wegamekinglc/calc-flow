"""Restore a partly filled ten-tick window after 40 windows have closed."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from measure import fingerprint

import benchmarks.engine_stream as stream
from benchmarks.engine_comparison import EngineCase
from calc_flow import _native
from scripts.benchmark_suite.catalog import engine_cases


async def restore(arm):
    lib = Path(os.environ[arm.upper() + "_SITE"]) / "calc_flow/_native.so"
    assert Path(_native.__file__).resolve() == lib.resolve()
    assert sorted(os.sched_getaffinity(0)) == [20, 22]
    jobs = []
    start = stream._start_replay_job

    async def capture(*args, **kwargs):
        response = await start(*args, **kwargs)
        jobs.append(response[2])
        return response

    # Each key produces one output per ten input ticks. The final five
    # ticks before the cut belong to the first window resumed in job two.
    prefix = 64 * 405
    case = next(
        c
        for c in engine_cases(2 * prefix)
        if c["id"] == f"engines/{2 * prefix}/calc-flow-stream/window_sum"
    )
    case.update(batch_rows=prefix, checkpoint_interval_millis=100)
    with tempfile.TemporaryDirectory(dir=os.environ["ROLLING_OUT"]) as root:
        engine = EngineCase(case, Path(root))
        try:

            def plan():
                return stream.stream_plan(
                    "window_sum",
                    engine.data.table,
                    engine.data.dimension,
                    batch_rows=prefix,
                )

            with (
                patch.object(
                    stream, "_checkpoint_prefix_rows", return_value=(prefix, 64 * 40)
                ),
                patch.object(stream, "_start_replay_job", capture),
            ):
                table, _, evidence = await stream.run_variant_stream(
                    plan,
                    engine.streams,
                    Path(root),
                    engine.expected.num_rows,
                    case=case,
                )
            epoch = evidence["resumed_last_completed_epoch"]
            assert evidence["recovery"] == "verified"
            assert evidence["rows_before_checkpoint"] == prefix
            assert epoch in evidence["nonterminal_epochs"]
            assert [j.status()["state"] for j in jobs] == ["cancelled", "completed"]
            print(
                json.dumps(
                    dict(
                        arm=arm,
                        epoch=epoch,
                        prefix=prefix,
                        digest=fingerprint(table),
                        **engine.validate(table),
                    )
                )
            )
        finally:
            await engine.loop.shutdown_asyncgens()
            engine.loop.close()


if __name__ == "__main__":
    asyncio.run(restore(sys.argv[1]))
