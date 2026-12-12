"""Scheduled connector cases share the standalone adapter inventory."""

from __future__ import annotations

import json
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "benchmarks" / "connectors"
CONNECTOR_MATRIX = json.loads((ASSETS / "matrix.json").read_text(encoding="utf-8"))
CONNECTOR_FAMILY = "connectors"
ENGINES = ("calcflow", "arroyo", "risingwave")


def connector_cases() -> list[dict]:
    return [
        {
            "id": f"{CONNECTOR_FAMILY}/{scenario}/{engine}",
            "family": CONNECTOR_FAMILY,
            "scenario": scenario,
            "backend": engine,
            "rows": 24_000 if scenario == "kafka" else 2_400,
            "scope": "engine-launch-to-verified-kafka-drain-v1"
            if scenario == "kafka"
            else "adapter-launch-to-verified-id-drain-v1",
            "direction": profile["direction"],
            "capability": profile[engine],
        }
        for scenario, profile in CONNECTOR_MATRIX["scenarios"].items()
        for engine in ENGINES
    ]
