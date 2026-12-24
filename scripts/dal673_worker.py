"""One prepared scheduled SQL ASOF fixture in an isolated diagnostic wheel."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from time import perf_counter_ns

from benchmarks.engine_comparison import EngineCase
from scripts.dal673_asof import CASE_ID, ROWS, segments


class TimedAsof(EngineCase):
    def __init__(self, case: dict, root: Path) -> None:
        if case["id"] != CASE_ID:
            raise ValueError("unexpected diagnostic workload")
        super().__init__(case, root)
        # Keep the suite's actual compiled plan, aliases and immutable Arrow inputs.
        prepared = inspect.getclosurevars(self.calculate).nonlocals
        self.plan = prepared["plan"]
        self.inputs = prepared["inputs"]
        if self.inputs["reference"] is not self.inputs["input"]:
            raise ValueError("ASOF no longer shares its input")
        digest = hashlib.sha256(self.data.table.schema.serialize())
        for batch in self.data.table.to_batches():
            digest.update(batch.serialize())
        self.input_hash = digest.hexdigest()

    def sample(self) -> dict:
        start = perf_counter_ns()
        result = self.plan.execute(self.inputs)
        table = result.outputs["output"].to_pyarrow()
        elapsed = perf_counter_ns() - start

        # Read the native plan-local counters and check order outside the timer.
        (metric,) = result.datafusion_metrics
        phases = segments(metric, elapsed)
        correctness = self.validate(table)
        if (
            correctness["finite_rows"] != ROWS
            or correctness["max_abs_error"] != 0
            or not table["sequence"].equals(self.expected["sequence"])
            or not table["value"].equals(self.expected["value"])
        ):
            raise ValueError("ASOF did not reproduce the oracle in original row order")
        return {
            "started_ns": start,
            "seconds": elapsed / 1e9,
            "phases": phases,
            "metrics": metric,
            "correctness": {**correctness, "sequence_and_values_exact_in_order": True},
            "input_sha256": self.input_hash,
        }
