"""Reuse the checked SQL benchmark driver for synchronous export and pushes."""

from __future__ import annotations

import runpy
from pathlib import Path

root = Path(__file__).resolve().parent.parent
original = (root / "sql-checkpoint-rows-20261219" / "measure.py").read_text()
changes = [
    ("nanos, peak, allocated, snapshot", "nanos, peak, allocated, live, snapshot"),
    ("peak=int(peak),", "peak=int(peak), live=int(live),"),
    ('("full", "delta")', '("initial", "update", "full", "delta")'),
    ("captures_s=", "operations_s="),
    ("observe(workers[arm], 4,", "observe(workers[arm], 8,"),
    ("signal.alarm(210)", "signal.alarm(420)"),
    ("Path(__file__).resolve().parent.parent", f"Path({str(root)!r})"),
]
for before, after in changes:
    if before not in original:
        raise ValueError(f"missing upstream pattern {before}")
    original = original.replace(before, after)
script = Path("target/keyed-probe/measure.py")
script.write_text(original)
runpy.run_path(str(script), run_name="__main__")
