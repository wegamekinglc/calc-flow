from __future__ import annotations

import ctypes
import gc
import json
import os
import tempfile
import weakref
from pathlib import Path
from unittest.mock import patch

import measure

from benchmarks import engine_comparison as suite
from benchmarks import engine_stream as stream
from calc_flow import _native


class MallInfo(ctypes.Structure):
    _fields_ = [
        (field, ctypes.c_size_t)
        for field in (
            "arena",
            "ordblks",
            "smblks",
            "hblks",
            "hblkhd",
            "usmblks",
            "fsmblks",
            "uordblks",
            "fordblks",
            "keepcost",
        )
    ]


def main():
    libc = ctypes.CDLL(None)
    libc.mallinfo2.argtypes = []
    libc.mallinfo2.restype = MallInfo
    libc.malloc_trim.argtypes = [ctypes.c_size_t]
    libc.malloc_trim.restype = ctypes.c_int
    sinks = []
    original = stream._CollectSink.open

    async def opened(sink):
        sinks.append(weakref.ref(sink))
        await original(sink)

    def mark(i, stage):
        snap = measure.snapshot()
        info = libc.mallinfo2()
        print(
            json.dumps(
                dict(
                    sample=i,
                    stage=stage,
                    anon=snap["RssAnon"] * 1024,
                    rss=snap["VmRSS"] * 1024,
                    used=info.uordblks,
                    free=info.fordblks,
                    mapped=info.hblkhd,
                    live_sinks=sum(ref() is not None for ref in sinks),
                    arrow=snap["arrow_bytes"],
                )
            ),
            flush=True,
        )

    assert os.sched_getaffinity(0) == {20, 22, 24, 26}
    print(json.dumps(dict(digest=measure.digest(Path(_native.__file__)))))
    with (
        tempfile.TemporaryDirectory(dir=Path("target")) as root,
        patch.object(stream._CollectSink, "open", opened),
    ):
        case = suite.EngineCase(
            dict(rows=10_000_000, backend="calc-flow-stream", scenario="filter"),
            Path(root),
        )
        try:
            for i in range(11):
                mark(i, "before")
                result, _ = case._stream()
                mark(i, "output")
                measure.verify_lifecycle(case, "stream", result)
                mark(i, "checked")
                del result
                mark(i, "released")
            gc.collect()
            mark(i, "collected")
            libc.malloc_trim(0)
            mark(i, "trimmed")
        finally:
            case.close()


if __name__ == "__main__":
    main()
