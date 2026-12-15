"""Check single-worker and short-batch fallbacks without timing them."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from cases import CASES, validate, workload
from measure import fingerprint, observe

import benchmarks.engine_stream as stream
from calc_flow import Runtime, _native


async def check(name, threads):
    shape = None if threads == 1 else (12800, 64, 100)
    program, events, expected = workload(name, shape=shape)
    rows = len(next(iter(expected.values())))
    ready = stream._measure_ready_clock
    info = {}

    async def inspect(bindings, **kwargs):
        result = await ready(bindings, **kwargs)
        status = bindings.job.status()
        if len(status["rolling_metrics"]) != 1:
            raise ValueError("expected one rolling operator")
        info.update(observe(status))
        info["batches"] = len(bindings.sink.tables)
        return result

    with (
        tempfile.TemporaryDirectory(dir=os.environ["ROLLING_OUT"]) as root,
        patch.object(stream, "_measure_ready_clock", inspect),
    ):
        table, _ = await stream.run_stream(
            program.compile_stream(Runtime()), {"input": events}, Path(root), rows
        )
    if info["rolling_lanes"] or info["parallel_rows"] or table.num_rows != rows:
        raise ValueError(info)
    return dict(
        case=name,
        threads=threads,
        rows=rows,
        batches=info["batches"],
        lanes=info["rolling_lanes"],
        max_error=validate(table, expected),
        digest=fingerprint(table),
    )


async def main(arm):
    site = Path(os.environ[arm.upper() + "_SITE"]) / "calc_flow/_native.so"
    if Path(_native.__file__).resolve() != site.resolve():
        raise ValueError("wrong build")
    threads = int(os.environ["TOKIO_WORKER_THREADS"])
    for name in CASES:
        if threads == 2 and name == "3000-stocks":
            continue
        print(json.dumps(await check(name, threads)), flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
