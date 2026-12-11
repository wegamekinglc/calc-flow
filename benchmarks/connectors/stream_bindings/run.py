"""Compare explicit and logical Python bindings on the same native stream."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import signal
import statistics
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from benchmarks.connectors.batch_parquet.run import (
    BUDGET_SECONDS,
    INVOCATION_SECONDS,
    PAIRS,
    POLL_SECONDS,
    ROUNDS,
    save,
    sha256,
    worker_usage,
)
from scripts.benchmark_suite.statistics import paired_round

FILES = 4
ROWS_PER_FILE = 1024
ROWS = FILES * ROWS_PER_FILE
INPUT_SCHEMA = pa.schema([pa.field("qty", pa.int64(), nullable=False)])
OUTPUT_SCHEMA = pa.schema([pa.field("new_qty", pa.int64(), nullable=False)])
ARMS = ("baseline", "candidate")


async def worker(arm: str, source: Path, run: Path) -> None:
    import calc_flow as cf

    orders = cf.table_input("orders", schema=[cf.Field("qty", "int64", nullable=False)])
    program = cf.Program(
        "connector_benchmark",
        mode="stream",
        outputs={
            "adjusted": orders.with_columns(new_qty=orders["qty"] + 1).select("new_qty")
        },
    )
    source_options = {"path": str(source), "format": "parquet"}
    sink_options = {"path": str(run / "published"), "output": "selected"}
    state = run / "state"
    start = time.monotonic()
    if arm == "baseline":
        document = program.to_project().model_dump()
        identity = {
            "connector": {
                "provider": "calc-flow-connectors",
                "name": "file",
                "version": "2.0.0",
            },
            "format": {"name": "parquet", "version": "1"},
        }
        document["sources"] = [
            {
                **identity,
                "binding": "input",
                "schema": [{"name": "qty", "data_type": "int64", "nullable": False}],
                "options": source_options,
                "watermark": {"policy": "disabled"},
            }
        ]
        document["sinks"] = [
            {
                **identity,
                "binding": "output",
                "options": sink_options,
                "delivery": "exactly_once",
            }
        ]
        document["state"] = {"root": str(state)}
        plan = cf.Runtime().compile_stream_project(
            cf.ProjectDocument.model_validate(document).canonical_json()
        )
        job = await cf.StreamingRunner(plan).start_async()
    else:
        sources = {
            "orders": cf.io.stream_source(
                "file", "2.0.0", format=("parquet", "1"), options=source_options
            )
        }
        sinks = {
            "adjusted": cf.io.stream_sink(
                "file",
                "2.0.0",
                format=("parquet", "1"),
                options=sink_options,
                delivery="exactly_once",
            )
        }
        job = await program.start_stream_async(
            sources, sinks, checkpoint_directory=state
        )
    started = time.monotonic() - start
    try:
        result = await job.wait_async()
        delivery = job.status()["delivery"]["output"]["effective"]
        if result.state != "completed" or delivery != "exactly_once":
            raise RuntimeError("worker requires terminal exactly-once delivery")
    finally:
        await job.cancel_async()
    print(
        json.dumps(
            {
                "startup_seconds": started,
                "managed_job_seconds": time.monotonic() - start,
                "effective_delivery": delivery,
            },
            allow_nan=False,
        )
    )


def fixture(source: Path) -> dict[str, str]:
    source.mkdir()
    for index in range(FILES):
        start = index * ROWS_PER_FILE
        table = pa.Table.from_arrays(
            [pa.array(range(start, start + ROWS_PER_FILE))], schema=INPUT_SCHEMA
        )
        pq.write_table(table, source / f"{index:02d}.parquet", compression="snappy")
    return {path.name: sha256(path) for path in sorted(source.iterdir())}


def readback(target: Path) -> list[Path]:
    epochs = sorted(target.glob("epoch=*"), key=lambda p: int(p.name.split("=")[1]))
    values = []
    parts = []
    for epoch in epochs:
        manifest = json.loads((epoch / "manifest.json").read_text(encoding="utf-8"))
        files = sorted(epoch.glob("part-*.parquet"))
        if [path.name for path in files] != manifest["parts"]:
            raise ValueError(f"committed manifest part inventory differs at {epoch}")
        epoch_rows = 0
        for path in files:
            batch = pq.ParquetFile(path).read()
            if not batch.schema.equals(OUTPUT_SCHEMA, check_metadata=False):
                raise ValueError(f"committed schema differs at {path}")
            values.extend(batch.column("new_qty").to_pylist())
            epoch_rows += batch.num_rows
        if epoch_rows != manifest["rows"]:
            raise ValueError(f"committed manifest row count differs at {epoch}")
        parts.extend(files)
    if values != list(range(1, ROWS + 1)):
        raise ValueError(
            f"committed output differs from the ordered oracle at {target}"
        )
    return parts


async def _first_publication(
    process: asyncio.subprocess.Process,
    target: Path,
    run: Path,
    arm: str,
    started: float,
    deadline: float,
) -> float:
    first = None
    while time.monotonic() < deadline:
        if first is None and next(target.glob("epoch=*/part-*.parquet"), None):
            first = time.monotonic() - started
        if process.returncode is not None:
            if process.returncode or first is None:
                raise RuntimeError(f"{arm} exited {process.returncode} at {run}")
            return first
        await asyncio.sleep(POLL_SECONDS)
    raise TimeoutError(f"{arm} timed out at {run}")


async def _invoke_worker(
    arm: str, source: Path, run: Path, cpus: str, deadline: float
) -> tuple[float, float]:
    with (
        (run / "stdout.log").open("w", encoding="utf-8") as stdout,
        (run / "stderr.log").open("w", encoding="utf-8") as stderr,
    ):
        start = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            "/usr/bin/taskset",
            "-c",
            cpus,
            "/usr/bin/time",
            "-f",
            "%U,%S,%M",
            "-o",
            str(run / "usage.csv"),
            sys.executable,
            "-m",
            "benchmarks.connectors.stream_bindings.run",
            "--worker",
            arm,
            str(source),
            str(run),
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            first = await _first_publication(
                process,
                run / "published" / "selected",
                run,
                arm,
                start,
                min(deadline, start + INVOCATION_SECONDS),
            )
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, 0)
                raise RuntimeError(f"{arm} left a live process group at {run}")
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await asyncio.wait_for(process.wait(), timeout=5)
    return start, first


def run_once(
    arm: str, source: Path, run: Path, cpus: str, deadline: float
) -> dict[str, object]:
    run.mkdir()
    target = run / "published" / "selected"
    start, first_visible = asyncio.run(_invoke_worker(arm, source, run, cpus, deadline))
    parts = readback(target)
    drain = time.monotonic() - start
    published = {str(path.relative_to(target)): sha256(path) for path in parts}
    return {
        "arm": arm,
        "launch_monotonic_seconds": start,
        "first_visible_seconds": first_visible,
        "drain_seconds": drain,
        "rows_per_second": ROWS / drain,
        "verified_ordered_rows": ROWS,
        "published_bytes": sum(path.stat().st_size for path in parts),
        "published_sha256": published,
        **json.loads((run / "stdout.log").read_text(encoding="utf-8")),
        **worker_usage(run / "usage.csv"),
    }


def _verdict(intervals: list[dict]) -> str:
    threshold = 5 + 1e-12
    if all(interval["low"] > threshold for interval in intervals):
        return "regression"
    if any(interval["high"] > threshold for interval in intervals):
        return "inconclusive"
    if all(interval["high"] < -threshold for interval in intervals):
        return "improved"
    return "no-confirmed-regression"


def _medians(observations: list[dict]) -> dict[str, float]:
    names = (
        "first_visible_seconds",
        "drain_seconds",
        "rows_per_second",
        "startup_seconds",
        "managed_job_seconds",
        "engine_cpu_seconds",
        "engine_peak_rss_bytes",
        "published_bytes",
    )
    return {
        name: statistics.median(sample[name] for sample in observations)
        for name in names
    }


def summarize(rounds: list[list[dict]]) -> dict[str, object]:
    intervals = [
        paired_round(
            [pair["baseline"]["drain_seconds"] for pair in round_],
            [pair["candidate"]["drain_seconds"] for pair in round_],
        )
        for round_ in rounds
    ]
    return {
        "verdict": _verdict(intervals),
        "paired_round_intervals": intervals,
        "medians": {
            arm: _medians([pair[arm] for round_ in rounds for pair in round_])
            for arm in ARMS
        },
    }


def _release_identity(
    release_manifest: Path | None, module_hash: str, revision: str
) -> dict | None:
    if release_manifest is None:
        return None
    from scripts.benchmark_suite.release import load_release

    release = load_release(release_manifest)
    if (release["native_sha256"], release["git_sha"]) != (module_hash, revision):
        raise ValueError(
            "installed benchmark release differs from checkout or manifest"
        )
    return release


def _environment(output: Path, module: Path, release_manifest: Path | None) -> dict:
    from scripts.profile_warm_stream import source_identity

    identity = {
        path.relative_to(module.parent).as_posix(): sha256(path)
        for path in sorted(module.parent.rglob("*.py"))
    }
    identity[module.name] = sha256(module)
    save(output / "source-sha256.json", identity)
    workspace = asyncio.run(source_identity(Path.cwd()))
    return {
        "host": platform.uname()._asdict(),
        "python": platform.python_version(),
        "interpreter": sys.executable,
        "pyarrow": pa.__version__,
        "native_module": str(module),
        "workspace_checkout": workspace["git_sha"],
        "workspace_source": workspace,
        "release": _release_identity(
            release_manifest, identity[module.name], workspace["git_sha"]
        ),
        "sha256": {
            "interpreter": sha256(Path(sys.executable)),
            "native_module": identity[module.name],
            "harness": sha256(Path(__file__)),
            "lockfile": sha256(Path("Cargo.lock")),
            "source_manifest": sha256(output / "source-sha256.json"),
        },
    }


def _measure_pairs(
    source: Path, output: Path, cpus: str, deadline: float, report: dict
) -> None:
    for round_number in range(ROUNDS):
        round_ = []
        report["rounds"].append(round_)
        for pair_number in range(PAIRS):
            pair = {}
            round_.append(pair)
            sequence = ARMS if (round_number + pair_number) % 2 == 0 else ARMS[::-1]
            for arm in sequence:
                run = output / f"round-{round_number}-pair-{pair_number}-{arm}"
                pair[arm] = run_once(arm, source, run, cpus, deadline)
                save(output / "results.json", report)


def _verify_run(deadline: float, module: Path, source: Path, report: dict) -> None:
    if time.monotonic() > deadline:
        raise TimeoutError("measurement exceeded its wall-clock budget")
    if sha256(module) != report["environment"]["sha256"]["native_module"]:
        raise ValueError("native module changed during the measurement")
    if {path.name: sha256(path) for path in sorted(source.iterdir())} != report[
        "fixture_sha256"
    ]:
        raise ValueError("source fixture changed during the measurement")


def run(output: Path, cpus: str, release_manifest: Path | None) -> None:
    from calc_flow import _native

    start = time.monotonic()
    deadline = start + BUDGET_SECONDS
    output.mkdir(parents=True)
    source = output / "source"
    module = Path(_native.__file__)
    rounds = []
    report = {
        "status": "incomplete",
        "parameters": {
            "control": "explicit project-v3 bindings on the same native module",
            "workload": "native file stream, row projection, exactly-once Parquet sink",
            "input_files": FILES,
            "input_rows_per_file": ROWS_PER_FILE,
            "rows": ROWS,
            "rounds": ROUNDS,
            "pairs_per_round": PAIRS,
            "wall_clock_budget_seconds": BUDGET_SECONDS,
            "per_invocation_seconds": INVOCATION_SECONDS,
            "poll_interval_seconds": POLL_SECONDS,
            "engine_cpus": cpus,
            "observer_cpus": sorted(os.sched_getaffinity(0)),
            "verification": "independent PyArrow schema and ordered readback",
        },
        "environment": _environment(output, module, release_manifest),
        "rounds": rounds,
    }
    try:
        report["fixture_sha256"] = fixture(source)
        report["warmup"] = [
            run_once(arm, source, output / f"warmup-{arm}", cpus, deadline)
            for arm in ARMS
        ]
        _measure_pairs(source, output, cpus, deadline, report)
        _verify_run(deadline, module, source, report)
        report["summary"] = summarize(rounds)
        report["status"] = "complete"
    except (OSError, ValueError, RuntimeError) as error:
        report["error"] = str(error)
        raise
    finally:
        report["elapsed_wall_seconds"] = time.monotonic() - start
        save(output / "results.json", report)


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        asyncio.run(worker(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--release-manifest", type=Path)
    args = parser.parse_args()
    run(args.output.resolve(), args.cpus, args.release_manifest)


if __name__ == "__main__":
    main()
