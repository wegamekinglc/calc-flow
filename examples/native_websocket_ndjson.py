"""Run a connector-backed streaming project whose output is a Linux pipe."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from calc_flow import Runtime, StreamingRunner


async def run(project: Path) -> None:
    plan = Runtime().compile_stream_project(project.read_text(encoding="utf-8"))
    job = await StreamingRunner(plan).start_async()
    try:
        outcome = await job.wait_async()
    except BaseException:
        await job.cancel_async()
        raise
    if outcome.state != "completed":
        raise RuntimeError(f"stream did not complete: {outcome}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    asyncio.run(run(parser.parse_args().project))


if __name__ == "__main__":
    main()
