"""Check an actual durable cut, cancellation and restart between two full cycles."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from measure import fingerprint

import benchmarks.engine_stream as es
from benchmarks.engine_comparison import EngineCase


def run():
    jobs = []
    start_job = es._start_replay_job

    async def capture(*args, **kwargs):
        result = await start_job(*args, **kwargs)
        jobs.append(result[2])
        return result

    case = dict(
        family="engines",
        backend="calc-flow-stream",
        scenario="sma20",
        rows=524_288,
        batch_rows=262_144,
        checkpoint_interval_millis=100,
    )
    with tempfile.TemporaryDirectory(dir=os.environ["ROLLING_OUT"]) as root:
        engine = EngineCase(case, Path(root))
        try:
            with patch.object(es, "_start_replay_job", capture):
                result, _, evidence = engine._stream()
            checked = engine.validate(result)
            metrics = []
            for job in jobs:
                status = job.status()
                watermark = next(iter(status["rolling_metrics"].values()))["watermark"]
                metrics.append(
                    [
                        status["state"],
                        watermark["numeric_lanes_started"],
                        watermark["numeric_parallel_rows"],
                    ]
                )
            if (
                evidence["recovery"] != "verified"
                or evidence["rows_before_checkpoint"] != 262_144
            ):
                raise ValueError(evidence)
            if [m[0] for m in metrics] != ["cancelled", "completed"]:
                raise ValueError(metrics)
            print(
                json.dumps(
                    dict(
                        checked=checked,
                        digest=fingerprint(result),
                        metrics=metrics,
                        cut=evidence["nonterminal_epochs"],
                        resumed=evidence["resumed_last_completed_epoch"],
                    )
                )
            )
        finally:
            engine.close()


if __name__ == "__main__":
    run()
