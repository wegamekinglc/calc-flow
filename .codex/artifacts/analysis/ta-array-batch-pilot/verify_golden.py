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
    "BOP": (0, ("float64",), ("Open", "High", "Low", "Close")),
    "SMA": (29, ("float64",), ("inReal",)),
    "BBANDS": (19, ("float64",) * 3, ("inReal",)),
    "MINMAXINDEX": (29, ("int32", "int32"), ("inReal",)),
    "CDLENGULFING": (2, ("int32",), ("Open", "High", "Low", "Close")),
    "SUPERTREND": (10, ("float64", "int32"), ("High", "Low", "Close")),
}
PILOT = ("BOP", "SMA", "BBANDS")


def run(root: Path, names: tuple[str, ...] | list[str]) -> dict[str, dict[str, object]]:
    evidence = {}
    for name in names:
        prefix, dtypes, roles = CASES[name]
        call = getattr(array.ta, name.lower())
        inputs = []
        for role in roles:
            payload = (root / "inputs" / f"{role}.f64").read_bytes()
            prices = np.frombuffer(payload, dtype="<f8")
            inputs.append(array.from_arrow(pa.array(prices)))
        prepared = call.prepare()
        if prepared.lookback != prefix:
            raise AssertionError(f"{name} lookback differs from the TA-Lib catalog")
        outputs = call(*inputs), prepared(*inputs)
        observed = []
        for output in outputs:
            columns = (output,) if isinstance(output, array.NativeArray) else output
            if len(columns) != len(dtypes):
                raise AssertionError(f"{name} returned an unexpected column count")
            column_checks = []
            for index, native in enumerate(columns):
                oracle = (root / "rust" / f"{name}.{index}.bin").read_bytes()
                arrow = native.to_arrow()
                if native.dtype != dtypes[index]:
                    raise AssertionError(f"{name} column {index} has unexpected dtype")
                if arrow.slice(0, prefix).null_count != prefix:
                    raise AssertionError(
                        f"{name} column {index} warmup validity mismatch"
                    )
                actual = arrow.slice(prefix).to_numpy(zero_copy_only=True).tobytes()
                if oracle != actual:
                    raise AssertionError(f"{name} column {index} differs from TA-Lib")
                column_checks.append(
                    {
                        "values_verified": len(actual) // (arrow.type.bit_width // 8),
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
    parser.add_argument("--names", nargs="+", choices=tuple(CASES), default=PILOT)
    args = parser.parse_args()
    print(json.dumps(run(args.catalog_dir, args.names), indent=2))
