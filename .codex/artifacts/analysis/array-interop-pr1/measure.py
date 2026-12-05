"""Measure four Python array interop workloads against two release builds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

CASES = {
    "small_f64": (32, 1024),
    "snapshot_control": (32, 1024),
    "large_f64": (262_144, 16),
    "nullable_reshape": (262_144, 64),
}


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def make_numpy_case(a, np, rows, candidate):
    source = np.frombuffer(np.arange(rows, dtype=np.float64).tobytes(), dtype="f8")
    if candidate:

        def run():
            return a.asarray(source, copy=False).to_numpy(copy=False)
    else:

        def run():
            return a.from_numpy(source).to_numpy()

    result = run()
    np.testing.assert_array_equal(result, source)
    shared = result.ctypes.data == source.ctypes.data
    assert not result.flags.writeable and shared == candidate
    return run, {
        "source_address": source.ctypes.data,
        "result_address": result.ctypes.data,
        "logical_payload_materializations_bytes": 0 if shared else 3 * source.nbytes,
    }


def make_arrow_case(a, np, pa, rows, candidate):
    offset = 11
    data = np.arange(rows + offset, dtype="f8")
    source = pa.array(data, mask=(data % 2) == 0).slice(offset, rows)

    def run():
        return a.reshape(a.from_arrow(source), (rows // 4, 4)).to_arrow()

    result = run()
    assert result.equals(source)
    masks = [col.buffers()[0].address for col in (source, result)]
    logical_values = [
        col.buffers()[1].address + col.offset * 8 for col in (source, result)
    ]
    assert logical_values[0] == logical_values[1]
    assert (masks[0] == masks[1]) == candidate
    assert result.offset == (offset if candidate else 0)
    return run, {
        "source_offset": source.offset,
        "result_offset": result.offset,
        "mask_addresses": masks,
        "value_logical_addresses": logical_values,
        "logical_payload_materializations_bytes": 0 if candidate else (rows + 7) // 8,
    }


def worker(root, role):
    sys.path.insert(0, root)
    import numpy as np
    import pyarrow as pa

    import calc_flow.array as a
    from calc_flow import _native

    extension = Path(_native.__file__).resolve()
    assert extension.is_relative_to(Path(root).resolve())
    candidate = role == "candidate"
    cases = {
        name: make_arrow_case(a, np, pa, rows, candidate)
        if name == "nullable_reshape"
        else make_numpy_case(a, np, rows, candidate and name != "snapshot_control")
        for name, (rows, _) in CASES.items()
    }
    print(
        json.dumps(
            {
                "extension": str(extension),
                "extension_sha256": digest(extension),
                "numpy": np.__version__,
                "pyarrow": pa.__version__,
                "verification": {
                    name: evidence for name, (_, evidence) in cases.items()
                },
            }
        ),
        flush=True,
    )
    for line in sys.stdin:
        case = line.strip()
        run, _ = cases[case]
        _, repeats = CASES[case]
        started = time.perf_counter_ns()
        for _ in range(repeats):
            run()
        print(time.perf_counter_ns() - started, flush=True)


def read(worker):
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f"interop worker stopped with status {worker.poll()}")
    return json.loads(line)


def timed(worker, case):
    worker.stdin.write(f"{case}\n")
    worker.stdin.flush()
    return read(worker)


def cpu_ticks(core):
    with Path("/proc/stat").open() as stream:
        numbers = [
            int(number)
            for number in next(
                line.split()[1:9] for line in stream if line.startswith(f"cpu{core} ")
            )
        ]
    return sum(numbers), numbers[3] + numbers[4]


def collect(args):
    project = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(project))
    from scripts.benchmark_suite.statistics import paired_round

    started = time.monotonic()
    os.sched_setaffinity(0, {args.cpu})
    siblings = Path(
        f"/sys/devices/system/cpu/cpu{args.cpu}/topology/thread_siblings_list"
    )
    peers = set()
    for entry in siblings.read_text().strip().split(","):
        bounds = [int(core) for core in entry.split("-")]
        peers.update(range(bounds[0], bounds[-1] + 1))
    peers.discard(args.cpu)
    before = {core: cpu_ticks(core) for core in peers}
    arms = ("baseline", "candidate")
    workers = {}
    try:
        for role in arms:
            root = Path(getattr(args, role)).resolve()
            workers[role] = subprocess.Popen(
                [sys.executable, __file__, "--worker", str(root), role],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=dict(
                    os.environ,
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                ),
            )
        metadata = {role: read(process) for role, process in workers.items()}
        results = {}
        for case, (rows, repeats) in CASES.items():
            for process in workers.values():
                timed(process, case)
            rounds = []
            for round_number in range(2):
                samples = []
                for pair in range(10):
                    order = arms if (round_number + pair) % 2 == 0 else arms[::-1]
                    samples.append(
                        {role: timed(workers[role], case) / repeats for role in order}
                    )
                measures = {role: [pair[role] for pair in samples] for role in arms}
                rounds.append(
                    {
                        "pairs_ns_per_call": samples,
                        "median_ns_per_call": {
                            role: statistics.median(values)
                            for role, values in measures.items()
                        },
                        "candidate_change_percent": paired_round(
                            measures["baseline"], measures["candidate"]
                        ),
                    }
                )
            results[case] = dict(
                rows=rows, calls_per_observation=repeats, rounds=rounds
            )
    finally:
        for process in workers.values():
            process.stdin.close()
            process.stdout.close()
            process.wait(timeout=5)
    after = {core: cpu_ticks(core) for core in peers}
    print(
        json.dumps(
            {
                "seconds": time.monotonic() - started,
                "cpu": args.cpu,
                "host": platform.platform(),
                "cpu_model": next(
                    line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")
                ),
                "sibling_busy_fraction": {
                    core: 1 - (after[core][1] - idle) / (after[core][0] - total)
                    for core, (total, idle) in before.items()
                },
                "python": sys.version,
                "worker": metadata,
                "source_ids": args.source_ids,
                "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
                "release_build": "legacy-python, release, LTO=false, codegen-units=16",
                "protocol_sha256": digest(Path(__file__).with_name("protocol.md")),
                "script_sha256": digest(__file__),
                "cases": results,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("baseline")
        parser.add_argument("candidate")
        parser.add_argument("--cpu", type=int, default=4)
        parser.add_argument("--source-ids", nargs=2, required=True)
        collect(parser.parse_args())
