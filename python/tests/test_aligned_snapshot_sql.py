from __future__ import annotations

import asyncio
import os

import pyarrow as pa
import pytest

import calc_flow as cf

_SCHEMA = pa.schema([("value", pa.int64())])


def _program():
    result = cf.aligned_snapshot_sql(
        "SELECT p.value + q.value AS value FROM p CROSS JOIN q",
        p=cf.table_input("left", schema=_SCHEMA),
        q=cf.table_input("right", schema=_SCHEMA),
    )
    return cf.Program("aligned", engine="streaming", outputs={"result": result})


class _Source:
    def __init__(self, records, *, pause=None):
        self.records = tuple(records)
        self.pause = pause
        self.paused = asyncio.Event()
        self.index = 0
        self.opened_at = None

    def capabilities(self):
        return cf.SourceCapabilities(
            cf.ReplayPositioning.EXACT_PAUSE_REPORT_AND_SEEK,
            cf.SourceDeliveryCapability.LOSSLESS,
            max_batch_rows=8,
            max_batch_bytes=1 << 20,
            native_watermarks=cf.NativeWatermarkCapability.NEVER_EMITS,
        )

    async def open(self, cursor):
        self.index = 0 if cursor is None else cursor.payload["index"]
        self.opened_at = self.index

    async def next(self):
        if self.index == self.pause:
            self.paused.set()
            await asyncio.sleep(0)
            return cf.Idle()
        if self.index == len(self.records):
            return None
        cut, values = self.records[self.index]
        self.index += 1
        batch = cf.Batch.from_pyarrow(
            pa.table({"value": values}, schema=_SCHEMA), {"cut_id": cut}
        )
        return cf.Data(
            batch, cf.Cursor(self.index.to_bytes(8, "big"), {"index": self.index})
        )

    async def close(self):
        pass


class _Sink:
    def __init__(self):
        self.batches = []

    async def open(self):
        pass

    async def write(self, batch):
        self.batches.append(
            (batch.metadata["cut_id"], batch.to_pyarrow().column("value").to_pylist())
        )

    async def close(self):
        pass


def _runner(left, right, sink, root):
    plan = _program().compile_stream()
    return cf.StreamingRunner(
        plan,
        {
            alias: cf.SourceBinding(source, watermark_policy=cf.DisabledWatermarks())
            for alias, source in (("p", left), ("q", right))
        },
        {"output": [cf.SinkBinding.ordinary("sink", sink)]},
        cf.ManagedCheckpointRuntime(root),
    )


@pytest.mark.parametrize("leading", ["p", "q"])
def test_aligned_snapshot_resumes_a_partial_v4_cut(tmp_path, leading):
    root = tmp_path
    if os.name == "nt":
        absolute = str(root.resolve())
        root = type(root)(
            "\\\\?\\UNC\\" + absolute[2:]
            if absolute.startswith("\\\\")
            else "\\\\?\\" + absolute
        )

    async def run():
        p = [(1, [10]), (2, [20])]
        q = [(1, [1]), (2, [2])]
        cut = (1, 0) if leading == "p" else (0, 1)
        left, right = _Source(p, pause=cut[0]), _Source(q, pause=cut[1])
        original = _Sink()
        job = await _runner(left, right, original, root).start_async()
        try:
            await asyncio.gather(left.paused.wait(), right.paused.wait())
            assert await job.trigger_checkpoint_async() == 1
            assert original.batches == []
        finally:
            assert (await job.cancel_async()).state == "cancelled"

        left, right = _Source(p), _Source(q)
        sink = _Sink()
        target = _runner(left, right, sink, root)
        report = await target.validate_operator_state_async(root)
        assert report.checkpoint.epoch == 1
        assert list(report.operators.values()) == [cf.OperatorStateValidation.PASSED]
        assert left.opened_at is right.opened_at is None
        assert not sink.batches
        resumed = await target.start_async()
        outcome = await resumed.wait_async()
        assert not outcome.errors, outcome.errors
        assert (left.opened_at, right.opened_at) == cut
        assert sink.batches == [(1, [11]), (2, [22])]

    asyncio.run(asyncio.wait_for(run(), timeout=30))


def test_aligned_snapshot_rejects_derived_inputs():
    left = cf.table_input("left", schema=_SCHEMA)
    with pytest.raises(ValueError, match="direct table inputs"):
        cf.aligned_snapshot_sql("SELECT * FROM p", p=left.select("value"))
