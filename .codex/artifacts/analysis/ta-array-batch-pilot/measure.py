"""Measure the TA-Lib pilot with a prepared result owner in each candidate arm."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa

from calc_flow import _native, array
from scripts.benchmark_suite.statistics import paired_round

CPU = 6
WINDOW = 20
SAMPLES = 10
WARMUP = 5


def native(data: np.ndarray) -> array.NativeArray:
    values = np.frombuffer(data.tobytes(), dtype=np.float64)
    return array.from_arrow(pa.array(values))


def elapsed(function, repeats: int) -> float:
    start = time.perf_counter_ns()
    for _ in range(repeats):
        function()
    return (time.perf_counter_ns() - start) / repeats


def measure(name, baseline, candidate, repeats: int) -> dict:
    for _ in range(WARMUP):
        baseline()
        candidate()
    rounds = []
    for round_number in range(2):
        left, right = [], []
        for pair in range(SAMPLES):
            if (round_number + pair) % 2:
                right.append(elapsed(candidate, repeats))
                left.append(elapsed(baseline, repeats))
            else:
                left.append(elapsed(baseline, repeats))
                right.append(elapsed(candidate, repeats))
        rounds.append(
            {
                "baseline_ns": left,
                "candidate_ns": right,
                "baseline_median_ns": statistics.median(left),
                "candidate_median_ns": statistics.median(right),
                "paired_percent": paired_round(left, right),
            }
        )
    return {"name": name, "repeats": repeats, "rounds": rounds}


def verify(left, right, atol: float = 0) -> None:
    left_arrow, right_arrow = left.to_arrow(), right.to_arrow()
    if left.shape != right.shape:
        raise RuntimeError("Result shapes differ")
    np.testing.assert_array_equal(
        left_arrow.is_null().to_pylist(), right_arrow.is_null().to_pylist()
    )
    np.testing.assert_allclose(
        left.to_numpy(fill_value=np.nan),
        right.to_numpy(fill_value=np.nan),
        atol=atol,
        rtol=0,
        equal_nan=True,
    )


def main() -> None:
    os.sched_setaffinity(0, {CPU})
    started = time.perf_counter()
    rows = np.arange(8192)
    prices = native(40 + ((rows * 17) % 103) / 8)
    spec = {"window": WINDOW, "min_periods": WINDOW}
    f_sma = array.ta.sma.prepare(time_period=WINDOW)
    base = 100 + rows % 211 / 16
    spread = np.where(rows % 5 == 0, 0, (rows % 7 + 1) / 4)
    prices_close = base + spread / 8
    owners = (native(base), native(base + spread), native(base), native(prices_close))
    f_bop = array.ta.bop.prepare()
    zero = array.from_arrow(pa.array([0.0]), shape=())

    def rolling_mean():
        return array.rolling_mean(prices, **spec)

    def native_bop_math():
        open_, high, low, close = owners
        width = array.subtract(high, low)
        movement = array.subtract(close, open_)
        fraction = array.divide(movement, width)
        positive = array.greater(width, zero)
        output = array.where_(positive, fraction, zero)
        return width, movement, fraction, positive, output

    def composed_bop():
        return native_bop_math()[-1]

    bop_result = f_bop(*owners)
    verify(composed_bop(), bop_result)
    oracle = np.zeros(rows.size)
    np.divide(prices_close - base, spread, out=oracle, where=spread > 0)
    np.testing.assert_array_equal(bop_result.to_numpy(), oracle)
    verify(rolling_mean(), f_sma(prices))

    extension = Path(_native.__file__)
    measurements = [
        measure("bop8192", composed_bop, lambda: f_bop(*owners), 96),
        measure("sma8192", rolling_mean, lambda: f_sma(prices), 96),
    ]
    print(
        json.dumps(
            {
                "extension": str(extension),
                "sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
                "revision": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "rustc": subprocess.check_output(
                    ["rustc", "--version"], text=True
                ).strip(),
                "python": sys.version,
                "numpy": np.__version__,
                "pyarrow": pa.__version__,
                "platform": platform.platform(),
                "cpu": CPU,
                "cpu_model": next(
                    row.split(":", 1)[1].strip()
                    for row in Path("/proc/cpuinfo").read_text().splitlines()
                    if row.startswith("model name")
                ),
                "bop_composed_retained_bytes": [
                    column.retained_buffer_bytes for column in native_bop_math()
                ],
                "bop_prepared_retained_bytes": bop_result.retained_buffer_bytes,
                "seconds": time.perf_counter() - started,
                "measurements": measurements,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
