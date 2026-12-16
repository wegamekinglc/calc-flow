"""Cancel a managed job and restore a second, complete input from its durable cut."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from cases import CASES, validate, workload
from measure import fingerprint

import benchmarks.engine_stream as stream
from calc_flow import Runtime, _native


async def restore(arm, name, batch_rows, entities):
    jobs = []
    start = stream._start_replay_job

    async def capture(*args, **kwargs):
        response = await start(*args, **kwargs)
        jobs.append(response[2])
        return response

    rows = 2 * batch_rows
    program, events, expected = workload(
        name, shape=(rows, entities, batch_rows // entities)
    )
    case = dict(
        scenario=name, rows=rows, batch_rows=batch_rows, checkpoint_interval_millis=100
    )
    with tempfile.TemporaryDirectory(dir=os.environ["ROLLING_OUT"]) as root:
        with patch.object(stream, "_start_replay_job", capture):
            table, _, evidence = await stream.run_variant_stream(
                lambda: program.compile_stream(Runtime()),
                {"input": events},
                Path(root),
                rows,
                case=case,
            )
        epoch = evidence["resumed_last_completed_epoch"]
        if (
            evidence["recovery"] != "verified"
            or evidence["rows_before_checkpoint"] != batch_rows
            or epoch not in evidence["nonterminal_epochs"]
        ):
            raise ValueError(evidence)
        statuses = [job.status() for job in jobs]
        if [s["state"] for s in statuses] != ["cancelled", "completed"]:
            raise ValueError("expected cancellation followed by recovery")
        lanes = 2 if batch_rows >= 262144 else 0
        work = batch_rows - entities
        for status in statuses:
            [rolling] = status["rolling_metrics"].values()
            m = rolling["watermark"]
            if (m["numeric_lanes_started"], m["numeric_parallel_rows"]) != (
                lanes,
                work if lanes else 0,
            ):
                raise ValueError((name, arm, m))
        return dict(
            rows=rows,
            lanes_per_batch=lanes,
            epoch=epoch,
            digest=fingerprint(table),
            max_error=validate(table, expected),
        )


async def main(arm):
    site = Path(os.environ[arm.upper() + "_SITE"]) / "calc_flow/_native.so"
    if Path(_native.__file__).resolve() != site.resolve():
        raise ValueError("wrong build")
    selected = (
        "variance20-2",
        "variance20-risk",
        "multi-2",
        "ma20-2",
        "correlation20-2",
        "covariance20-4",
        "rank20-2",
        "quantile20-4",
    )
    for name in selected:
        _, _, entities, ticks, _, _ = CASES[name]
        size = entities * ticks
        result = await restore(arm, name, size, entities)
        print(json.dumps(dict(case=name, arm=arm, **result)), flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
