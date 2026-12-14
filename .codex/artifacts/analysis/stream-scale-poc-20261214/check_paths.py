"""Exercise the real benchmark adapter, checking dispatch separately from timing."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path
from unittest.mock import patch

import benchmarks.engine_stream as es
from benchmarks.engine_comparison import EngineCase
from benchmarks.engine_window_managed_sharding import ManagedWindowShardingCase
from scripts.benchmark_suite.catalog import engine_cases


def exercise(scenario: str) -> None:
    case = next(
        c
        for c in engine_cases(1_000_000)
        if c["id"] == f"engines/1000000/calc-flow-stream/{scenario}"
    )
    with tempfile.TemporaryDirectory(dir=os.environ["POC_OUT"]) as d:
        harness = EngineCase(case, Path(d))
        try:
            output = harness.sample()["correctness"]
            if not output["passed"]:
                raise ValueError(output)
            print(scenario, output)
            harness.finish()
        finally:
            harness.close()


def check(lanes: int) -> None:
    missing = []
    for name in ("join", "sma20"):
        child = subprocess.run(
            [sys.executable, "-P", __file__, name],
            env=dict(os.environ, TOKIO_WORKER_THREADS=str(lanes)),
            text=True,
            stderr=subprocess.PIPE,
            check=True,
        )
        if f"poc {name} lanes={lanes}" not in child.stderr.splitlines():
            missing.append(name)
    if missing:
        raise AssertionError(f"expected {lanes}-lane path for {missing}")


def check_window() -> None:
    with patch.object(
        es, "StreamingRunner", partial(es.StreamingRunner, window_key_sharding=True)
    ):
        exercise("window_sum")
    with patch.dict(os.environ, CALC_FLOW_BENCHMARK_WINDOW_MANAGED_SHARDS="1"):
        for mode in ("restore", "demotion"):
            with tempfile.TemporaryDirectory(dir=os.environ["POC_OUT"]) as root:
                harness = ManagedWindowShardingCase({"scenario": mode}, Path(root))
                try:
                    sample = harness.sample()
                    print(
                        mode,
                        {
                            k: sample[k]
                            for k in ("terminal_epoch", "source_offset", "correctness")
                        },
                    )
                finally:
                    harness.close()


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] != "--two":
        exercise(sys.argv[1])
    else:
        check(2 if sys.argv[1:] == ["--two"] else 4)
        check_window()
