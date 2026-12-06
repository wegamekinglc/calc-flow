"""Compare the public pilot indicators to compact TA-Lib 0.8.4 golden buffers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from calc_flow import array

CASES = {
    "BOP": (0, ("Open", "High", "Low", "Close")),
    "SMA": (29, ("inReal",)),
    "BBANDS": (19, ("inReal",)),
}


def run(root: Path) -> dict[str, dict[str, object]]:
    evidence = {}
    for name, (prefix, roles) in CASES.items():
        call = getattr(array.ta, name.lower())
        inputs = []
        for role in roles:
            payload = (root / "inputs" / f"{role}.f64").read_bytes()
            prices = np.frombuffer(payload, dtype="<f8")
            inputs.append(array.from_arrow(pa.array(prices)))
        prepared = call.prepare()
        outputs = call(*inputs), prepared(*inputs)
        observed = []
        for output in outputs:
            columns = (output,) if isinstance(output, array.NativeArray) else output
            column_checks = []
            for index, native in enumerate(columns):
                oracle = (root / "rust" / f"{name}.{index}.bin").read_bytes()
                arrow = native.to_arrow()
                if arrow.slice(0, prefix).null_count != prefix:
                    raise AssertionError(
                        f"{name} column {index} warmup validity mismatch"
                    )
                actual = arrow.slice(prefix).to_numpy(zero_copy_only=True).tobytes()
                if oracle != actual:
                    raise AssertionError(f"{name} column {index} differs from TA-Lib")
                column_checks.append(
                    {
                        "values_verified": len(actual) // 8,
                        "sha256": hashlib.sha256(actual).hexdigest(),
                    }
                )
            observed.append(column_checks)
        if observed[0] != observed[1]:
            raise AssertionError(f"{name} direct and prepared outputs disagree")
        evidence[name] = {"warmup_nulls_per_column": prefix, "columns": observed[0]}
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.catalog_dir), indent=2))
