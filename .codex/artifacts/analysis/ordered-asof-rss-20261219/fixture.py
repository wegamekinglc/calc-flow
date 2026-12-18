"""Select the ordered workloads from the paired batch Join measurement."""

from __future__ import annotations

from pathlib import Path

root = Path(__file__).resolve().parent.parent
source = (root / "asof-input-memory-20261218" / "measure.py").read_text()
cases = """
CASES = {
    "ordered": (1_000_000, "CalcFlowOrderedAsofExec"),
    "permuted": (128_000, "CalcFlowOrderedAsofExec"),
    "late": (128_000, "CalcFlowOrderedAsofExec"),
}
ARMS = ("base", "candidate")
CORES = (20, 22, 24, 26)
CALLS = {"ordered": 24, "permuted": 24, "late": 48}
"""
fixture = """
            check = True
            if label in ("permuted", "late"):
                import numpy as np

                indices = np.arange(rows)
                if label == "permuted":
                    indices ^= 1
                else:
                    for batch in range(0, rows, 64_000):
                        for tile in range(batch, batch + 64_000, 8192):
                            end = min(tile + 8192, batch + 64_000)
                            indices[end-2:end] ^= 1
                table = case.data.table.take(indices)
                table = pa.Table.from_batches(table.to_batches(max_chunksize=64_000))
                case.data = replace(case.data, table=table)
"""
source = (
    source[: source.index("CASES =")] + cases + source[source.index("\n\ndef memory") :]
)
source = (
    source[: source.index("            check = label")]
    + fixture
    + source[source.index("            case.calculate =") :]
)
source = source.replace('label in ("reverse", "single")', "label in CASES")
source = source.replace("signal.alarm(580)", "signal.alarm(355)")
Path("target/ordered.py").write_text(source)
