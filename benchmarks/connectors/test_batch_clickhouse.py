"""Check finite ClickHouse timing boundaries with a synthetic worker."""

from __future__ import annotations

from types import SimpleNamespace

import pyarrow as pa

from benchmarks.connectors.batch_clickhouse import run


def test_sample_distinguishes_worker_exit_from_verified_drain(tmp_path, monkeypatch):
    expected = pa.table({"id": [3], "price": [0.75]}, schema=run.SCHEMA)

    def complete_worker(target):
        with pa.ipc.new_file(str(target / "rows.arrow"), run.SCHEMA) as writer:
            writer.write_table(expected)
        (target / "stdout.log").write_text('{"rows": 1, "collect_seconds": 0.25}')
        (target / "usage.csv").write_text("0.08,0.02,128")
        return 10.0, 0.5

    worker = SimpleNamespace(run=complete_worker)
    monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: 10.75))
    sample = run.sample(worker, tmp_path / "sample", expected)
    assert sample["worker_exit_seconds"] == 0.5
    assert sample["verified_drain_seconds"] == 0.75
    assert "first_visible_seconds" not in sample
