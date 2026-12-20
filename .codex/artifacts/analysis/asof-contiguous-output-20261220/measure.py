"""Check asof contiguous output with the existing paired SQL driver."""

from __future__ import annotations

import runpy
from pathlib import Path

root = Path(__file__).resolve().parent.parent
original = (root / "sql-checkpoint-rows-20261219" / "measure.py").read_text()
changes = [
    ('("full", "delta")', '("dense", "nullable")'),
    ("captures_s=", "cycles_s="),
    ("observe(workers[arm], 4,", "observe(workers[arm], 4,"),
    ("Path(__file__).resolve().parent.parent", f"Path({str(root)!r})"),
]
for before, after in changes:
    if before not in original:
        raise ValueError(f"missing upstream pattern {before}")
    original = original.replace(before, after)
script = Path("target/paired/measure.py")
script.write_text(original)
runpy.run_path(str(script), run_name="__main__")
