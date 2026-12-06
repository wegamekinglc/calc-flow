from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from calc_flow import array

parser = argparse.ArgumentParser()
parser.add_argument(
    "research_root", type=Path, help="TA-Lib upstream and catalog artifacts"
)
CATALOG = parser.parse_args().research_root
library = CATALOG / "upstream/deb/usr/lib/libta-lib.so.1.3.0"
core = ct.CDLL(str(library))
assert core.TA_Initialize() == 0
fn = core.TA_SUPERTREND
real = ct.POINTER(ct.c_double)
integer = ct.POINTER(ct.c_int)
fn.argtypes = [
    ct.c_int,
    ct.c_int,
    real,
    real,
    real,
    ct.c_int,
    ct.c_double,
    integer,
    integer,
    real,
    integer,
]
fn.restype = ct.c_int
column_bytes = [
    (CATALOG / "catalog/inputs" / f"{name}.f64").read_bytes()
    for name in ("High", "Low", "Close")
]
sources = [np.frombuffer(raw, dtype="<f8") for raw in column_bytes]
owners = [array.asarray(values) for values in sources]
rows = len(sources[0])
assert all(len(values) == rows for values in sources)
assert all(
    value.to_arrow().buffers()[1].address == source.ctypes.data
    for source, value in zip(sources, owners)
)
results = []
for period, multiplier in [(10, 3.0), (2, 1.0), (21, 0.0)]:
    first, count = ct.c_int(), ct.c_int()
    expected_line = np.empty(rows, dtype="float64")
    expected_trend = np.empty(rows, dtype="int32")
    code = fn(
        0,
        rows - 1,
        *(x.ctypes.data_as(real) for x in sources),
        period,
        multiplier,
        ct.byref(first),
        ct.byref(count),
        expected_line.ctypes.data_as(real),
        expected_trend.ctypes.data_as(integer),
    )
    assert code == 0 and first.value == period and count.value == rows - period
    plan = array.ta.supertrend.prepare(time_period=period, multiplier=multiplier)
    result = plan(*owners)
    line, signal = result.supertrend.to_arrow(), result.trend.to_arrow()
    assert line.null_count == signal.null_count == first.value
    assert line.buffers()[0].address == signal.buffers()[0].address
    line = line.slice(first.value).to_numpy(zero_copy_only=True)
    signal = signal.slice(first.value).to_numpy(zero_copy_only=True)
    expected_line = expected_line[: count.value]
    expected_trend = expected_trend[: count.value]
    assert line.tobytes() == expected_line.tobytes()
    assert signal.tobytes() == expected_trend.tobytes()
    results.append(
        {
            "period": period,
            "multiplier": multiplier,
            "count": count.value,
            "lookback": first.value,
            "direction_counts": {str(x): int((signal == x).sum()) for x in (-1, 1)},
            "line_sha256": hashlib.sha256(line).hexdigest(),
            "trend_sha256": hashlib.sha256(signal).hexdigest(),
        }
    )
assert core.TA_Shutdown() == 0
print(
    json.dumps(
        {
            "c_library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "platform": platform.platform(),
            "physical_input_addresses_match_native": True,
            "rows": rows,
            "fixtures": [hashlib.sha256(raw).hexdigest() for raw in column_bytes],
            "cases": results,
        },
        indent=2,
    )
)
