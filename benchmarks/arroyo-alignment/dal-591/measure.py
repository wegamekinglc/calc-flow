"""Compare the Python, native calc-flow and Arroyo NDJSON paths."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import itertools
import json
import math
import os
import platform
import signal
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from string import Template

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

ARMS = ("python", "native", "arroyo")
MAX_BYTES = 64 * 1024
ARROYO_QUERY = Template("""CREATE TABLE events (
  id BIGINT NOT NULL, k BIGINT NOT NULL, x BIGINT NOT NULL
) WITH (connector = 'websocket', endpoint = 'ws://127.0.0.1:$port',
        format = 'json', framing = 'newline');
SELECT id, x * 2 + 1 AS y FROM events WHERE k < 8;
""")


@dataclass(frozen=True)
class Case:
    name: str
    frame_rows: int
    frame_count: int
    gap_s: float


CASES = (Case("sparse", 1, 192, 0.002), Case("burst", 512, 32, 0))


@dataclass(frozen=True)
class Fixture:
    frames: tuple[bytes, ...]
    expected: list[dict[str, int]]


def fixture(case: Case) -> Fixture:
    total = case.frame_rows * case.frame_count
    records = [
        {"id": i, "k": 0 if i < 0 or i == total - 1 else i % 16, "x": i % 101 - 50}
        for i in range(-case.frame_rows, total)
    ]
    frames = tuple(
        b"".join(
            json.dumps(row).encode() + b"\n" for row in records[i : i + case.frame_rows]
        )
        for i in range(0, len(records), case.frame_rows)
    )
    expected = [{"id": r["id"], "y": r["x"] * 2 + 1} for r in records if r["k"] < 8]
    return Fixture(frames, expected)


def write_python_output(table) -> None:
    body = "".join(
        json.dumps(row, separators=(",", ":")) + "\n" for row in table.to_pylist()
    )
    sys.stdout.write(body)
    sys.stdout.flush()


async def python_worker(endpoint: str) -> None:
    import pyarrow as pa
    import pyarrow.json as paj

    import calc_flow as cf

    schema = pa.schema([(name, pa.int64()) for name in ("id", "k", "x")])
    source = cf.table_input("events", schema=schema)
    selected = source.filter(source["k"] < 8)
    output = selected.select("id", y=selected["x"] * 2 + 1)

    async def tables():
        async with connect(endpoint, compression=None, max_size=MAX_BYTES) as socket:
            async for frame in socket:
                yield paj.read_json(
                    io.BytesIO(frame),
                    read_options=paj.ReadOptions(use_threads=False),
                    parse_options=paj.ParseOptions(explicit_schema=schema),
                )

    async with output.stream(
        tables(),
        config=cf.StreamRuntimeConfig(checkpointing=False),
        watermarks=cf.DisabledWatermarks(),
    ) as results:
        async for table in results:
            await asyncio.to_thread(write_python_output, table)


def worker_command(args, arm: str, case: Case, port: int, root: Path):
    endpoint = f"ws://127.0.0.1:{port}"
    environment = {
        **os.environ,
        "DAL_591_WS_URL": endpoint,
        "TOKIO_WORKER_THREADS": "4",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "ARROW_NUM_THREADS": "1",
        "RUST_LOG": "warn",
        "ARROYO__DISABLE_TELEMETRY": "true",
        "ARROYO__DEFAULT_CHECKPOINT_INTERVAL": "1h",
        "ARROYO__PIPELINE__SOURCE_BATCH_SIZE": str(case.frame_rows),
        "ARROYO__PIPELINE__SOURCE_BATCH_LINGER": "100ms",
        "ARROYO__PIPELINE__ALLOWED_RESTARTS": "0",
        "ARROYO__ADMIN__HTTP_PORT": "0",
        "ARROYO__ADMIN__BIND_ADDRESS": "127.0.0.1",
        "ARROYO__API__BIND_ADDRESS": "127.0.0.1",
        "ARROYO__CONTROLLER__BIND_ADDRESS": "127.0.0.1",
        "ARROYO__WORKER__BIND_ADDRESS": "127.0.0.1",
    }
    if args.production:
        environment["DAL_591_STATE_DIR"] = str(root / "state")
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--production-worker",
            arm,
        ]
    elif arm == "python":
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--python-worker",
            endpoint,
        ]
    elif arm == "native":
        command = [str(args.native)]
    else:
        query = root / "query.sql"
        query.write_text(
            ARROYO_QUERY.substitute(port=int(port)),
            encoding="utf-8",
        )
        command = [
            str(args.arroyo),
            "run",
            "-p",
            "1",
            "--state-dir",
            str(root / "state"),
            str(query),
        ]
    if args.worker_cpus:
        command = ["taskset", "-c", args.worker_cpus, *command]
    return command, environment


class OutputObserver:
    def __init__(self, expected: list[dict[str, int]]) -> None:
        self.expected = expected
        self.arrivals: list[tuple[float, int]] = []
        self.warmed = asyncio.Event()
        self.finished = asyncio.Event()

    async def read(self, stream, *, allow_cli_output: bool) -> None:
        try:
            while line := await stream.readline():
                stamp = time.perf_counter()
                row = output_record(line, allow_cli_output=allow_cli_output)
                if row is not None:
                    self.accept(row, stamp)
        finally:
            self.finished.set()

    def accept(self, row, stamp: float) -> None:
        index = len(self.arrivals)
        if index >= len(self.expected) or row != self.expected[index]:
            raise ValueError(f"output {index} differs from the ordered oracle: {row!r}")
        self.arrivals.append((stamp, row["id"]))
        if row["id"] == -1:
            self.warmed.set()
        if len(self.arrivals) == len(self.expected):
            self.finished.set()


def output_record(line: bytes, *, allow_cli_output: bool) -> dict | None:
    try:
        row = json.loads(line)
    except ValueError as error:
        if allow_cli_output:
            return None
        raise ValueError(f"invalid NDJSON output: {line!r}") from error
    if isinstance(row, dict) and "id" in row:
        return row
    if allow_cli_output:
        return None
    raise ValueError(f"unexpected NDJSON row: {row!r}")


def peak_rss_kib(pid: int) -> int:
    status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    return next(
        int(line.split()[1])
        for line in status.splitlines()
        if line.startswith("VmHWM:")
    )


async def run_once(args, arm, case, scenario: Fixture, root):
    sent_all, close_source = asyncio.Event(), asyncio.Event()
    observer = OutputObserver(scenario.expected)
    sent: list[float] = []
    rss = {}

    async def publish(socket):
        try:
            await socket.send(scenario.frames[0])
            await observer.warmed.wait()
            for frame in scenario.frames[1:]:
                sent.append(time.perf_counter())
                await socket.send(frame)
                await asyncio.sleep(case.gap_s)
            sent_all.set()
            # Close only after the last expected output has reached the observer.
            await close_source.wait()
        except ConnectionClosed:
            return

    async with serve(publish, "127.0.0.1", 0, compression=None) as server:
        port = server.sockets[0].getsockname()[1]
        command, environment = worker_command(args, arm, case, port, root)
        with (root / "stderr.log").open("w+b") as stderr:
            process = await asyncio.create_subprocess_exec(  # nosec B603  # nosemgrep
                *command, env=environment, stdout=asyncio.subprocess.PIPE, stderr=stderr
            )
            reader = asyncio.create_task(
                observer.read(process.stdout, allow_cli_output=arm == "arroyo")
            )
            try:
                await asyncio.wait_for(observer.finished.wait(), 20)
                if len(observer.arrivals) != len(scenario.expected):
                    await reader
                    raise ValueError(
                        f"early output close after {len(observer.arrivals)}"
                        f"/{len(scenario.expected)} rows"
                    )
                await asyncio.wait_for(sent_all.wait(), 5)
                if args.production:
                    rss["peak_rss_kib"] = peak_rss_kib(process.pid)
                if arm == "arroyo":
                    process.send_signal(signal.SIGINT)
                else:
                    close_source.set()
                return_code = await asyncio.wait_for(process.wait(), 8)
                await reader
                if return_code != 0:
                    raise ValueError(f"worker exited {return_code}")
            except (ValueError, TimeoutError) as error:
                stderr.seek(0)
                details = stderr.read().decode(errors="replace")
                raise RuntimeError(f"{case.name}/{arm}: {error}\n{details}") from error
            finally:
                if process.returncode is None:
                    process.kill()
                await asyncio.gather(reader, return_exceptions=True)
                await process.stdout.read()
                await process.wait()
                observer.warmed.set()
                close_source.set()

    return {**run_metrics(case, sent, observer.arrivals), **rss}


def run_metrics(
    case: Case, sent: list[float], arrivals: list[tuple[float, int]]
) -> dict:
    formal = [(stamp, i) for stamp, i in arrivals if i >= 0]
    latencies = sorted(
        (stamp - sent[i // case.frame_rows]) * 1000 for stamp, i in formal
    )
    elapsed = formal[-1][0] - sent[0]
    return {
        "first_output_ms": (formal[0][0] - sent[0]) * 1000,
        "p50_ms": statistics.median(latencies),
        "p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1],
        "p99_ms": latencies[math.ceil(0.99 * len(latencies)) - 1],
        "elapsed_s": elapsed,
        "input_rows_per_s": case.frame_count * case.frame_rows / elapsed,
        "output_rows": len(formal),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def grouped_samples(samples: list[dict], case: Case, arms: tuple[str, ...]) -> dict:
    return {
        arm: [s for s in samples if s["case"] == case.name and s["arm"] == arm]
        for arm in arms
    }


def summary_medians(by_arm: dict, case: Case) -> dict:
    clocks = ("first_output_ms", "p50_ms", "p95_ms", "p99_ms")
    metrics = (*clocks, "input_rows_per_s") if case.gap_s == 0 else clocks
    return {
        arm: {
            metric: statistics.median(s[metric] for s in values) for metric in metrics
        }
        for arm, values in by_arm.items()
    }


def summarize(samples: list[dict], case: Case) -> dict:
    by_arm = grouped_samples(samples, case, ARMS)
    summary = summary_medians(by_arm, case)
    paired = list(
        zip(by_arm["python"], by_arm["native"], by_arm["arroyo"], strict=True)
    )
    summary["paired_ratios"] = {
        "python_over_native_p95": statistics.median(
            a["p95_ms"] / b["p95_ms"] for a, b, _ in paired
        ),
        "native_over_arroyo_p95": statistics.median(
            b["p95_ms"] / c["p95_ms"] for _, b, c in paired
        ),
    }
    if case.gap_s == 0:
        summary["paired_ratios"]["native_over_python_throughput"] = statistics.median(
            b["input_rows_per_s"] / a["input_rows_per_s"] for a, b, _ in paired
        )
        summary["paired_ratios"]["native_over_arroyo_throughput"] = statistics.median(
            b["input_rows_per_s"] / c["input_rows_per_s"] for _, b, c in paired
        )
    return summary


def production_summary(samples: list[dict], case: Case, arms: tuple[str, ...]) -> dict:
    by_arm = grouped_samples(samples, case, arms)
    summary = summary_medians(by_arm, case)
    for arm, values in by_arm.items():
        summary[arm]["peak_rss_kib"] = statistics.median(
            s["peak_rss_kib"] for s in values
        )
    summary["paired_vs_python"] = {
        arm: paired_vs_python(by_arm["python-both"], by_arm[arm], case)
        for arm in arms[1:]
    }
    return summary


def paired_vs_python(baseline, candidate, case: Case) -> dict:
    pairs = list(zip(baseline, candidate, strict=True))
    ratios = {
        "p95_speedup": statistics.median(a["p95_ms"] / b["p95_ms"] for a, b in pairs)
    }
    if case.gap_s == 0:
        ratios["throughput_speedup"] = statistics.median(
            b["input_rows_per_s"] / a["input_rows_per_s"] for a, b in pairs
        )
    return ratios


def arm_orders(args, arms: tuple[str, ...]):
    if args.smoke:
        return (arms,)
    if args.production:
        return tuple(arms[i:] + arms[:i] for i in range(len(arms)))
    return itertools.permutations(arms)


async def collect_samples(args, arms: tuple[str, ...]) -> list[dict]:
    samples = []
    with tempfile.TemporaryDirectory(
        dir=args.output.parent, prefix="dal-591-workers-"
    ) as work:
        for case in CASES:
            scenario = fixture(case)
            for round_id, order in enumerate(arm_orders(args, arms), 1):
                for arm in order:
                    root = Path(work) / f"{case.name}-{round_id}-{arm}"
                    root.mkdir()
                    metrics = await run_once(args, arm, case, scenario, root)
                    samples.append(
                        {"case": case.name, "round": round_id, "arm": arm, **metrics}
                    )
                    print(case.name, round_id, arm, flush=True)
    return samples


async def measure(args) -> dict:
    import pyarrow as pa
    import websockets

    import calc_flow._native as native

    if args.production:
        from production import ARMS as production_arms

    arms = production_arms if args.production else ARMS
    identity = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pyarrow": pa.__version__,
        "websockets": websockets.__version__,
        "calc_flow": native.version(),
        "worker_cpus": args.worker_cpus,
        "python_native_sha256": sha256(Path(native.__file__)),
    }
    if not args.production:
        identity.update(
            native_worker_sha256=sha256(args.native), arroyo_sha256=sha256(args.arroyo)
        )
    started = time.perf_counter()
    samples = await collect_samples(args, arms)
    return {
        "identity": identity,
        "acquisition_seconds": time.perf_counter() - started,
        "summary": {
            case.name: production_summary(samples, case, arms)
            if args.production
            else summarize(samples, case)
            for case in CASES
        },
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-worker", help=argparse.SUPPRESS)
    parser.add_argument("--production-worker", help=argparse.SUPPRESS)
    parser.add_argument(
        "--production", action="store_true", help="benchmark the production connectors"
    )
    parser.add_argument("--native", type=lambda value: Path(value).resolve())
    parser.add_argument("--arroyo", type=lambda value: Path(value).resolve())
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--worker-cpus", help="Linux taskset CPU list shared by the three workers"
    )
    parser.add_argument("--smoke", action="store_true", help="one round per case")
    args = parser.parse_args()
    if args.python_worker:
        asyncio.run(python_worker(args.python_worker))
        return
    if args.production_worker:
        from production import run

        asyncio.run(
            run(
                args.production_worker,
                os.environ["DAL_591_WS_URL"],
                Path(os.environ["DAL_591_STATE_DIR"]),
            )
        )
        return
    if args.output is None or (
        not args.production and not (args.native and args.arroyo)
    ):
        parser.error(
            "provide --output; the POC comparison also requires --native and --arroyo"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(asyncio.wait_for(measure(args), 600))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
