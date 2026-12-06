# Prepared native array graph evidence

A single installed ABI3 wheel supplies both arms. The eager arm uses prepared
TA-Lib indicators with the same immutable owners and releases the previous
arithmetic result at each assignment. The prepared graph takes all bindings
in one call, executes the same declared graph in Rust, and exports the same
Arrow results. The [measurement plan](measurement-plan.md) fixes the three
workloads and sample counts.

## Results

The measured source is `3139913a2d3eaee95f56ed78c9f1a20336e2cbb1`.
The Linux ABI3 wheel ran under CPython 3.13.9, NumPy 2.5.1, and PyArrow
24.0.0, pinned to CPU 4 with one numerical library thread. The final
incremental release build took 45.82 s. The study took 13.91 s, including
fixture construction, validation, warmup, paired timing, and memory processes.
[Raw observations and artifact hashes](results.json)

| Workload                            | Prepared eager p50 | Prepared graph p50 | Paired median changes |
|-------------------------------------|--------------------|--------------------|-----------------------|
| Three indicators, 32 rows           | 8.10 µs            | 6.98 µs            | −15.6%, −14.1%        |
| Three indicators, 8,192 raw rows    | 98.89 µs           | 98.79 µs           | −2.3%, −2.4%          |
| BOP and eight arithmetic operations | 47.98 ms           | 7.83 ms            | −83.7%, −84.3%        |

Both order-statistic intervals clear the 5% improvement threshold for the
32-row case and the 1,048,576-row arithmetic chain. The interval crosses zero
in the second round of the 8,192-row case. The arithmetic result measures the
combined effect of one graph binding, buffer reuse and the packed arithmetic
loop. The warm latency interval starts with a prepared plan and covers
input binding, calculation, Arrow output creation, and result release.

For the 1,048,576-row chain, median additional resident memory during the
call fell from 17.67 MiB to 8.85 MiB. The paired intervals for growth were
[−51.1%, −49.3%] and [−51.8%, −49.5%]. Median absolute process peaks were
143.10 MiB and 142.67 MiB, with intervals overlapping zero. The graph process
started this interval at 133.88 MiB and the eager process at 125.42 MiB.

Separately, the Rust test allocates the input fixture before the measured
region and runs BOP, addition and subtraction with 262,144 rows. The eager
control replaces each predecessor immediately. Rust peak live allocation
drops from 4,194,656 B to 2,097,392 B, cumulative allocation from 6,291,984 B
to 2,097,728 B, and allocations from 12 to 9. This instrument observes Rust
allocation on the calling thread.

Use the focused Rust command to replay that allocation test and the graph
regressions.

```bash
cargo test -p calc-flow --lib array::prepared -- --nocapture
```

## Results after complexity cleanup

The repeat study used source `8f863835bdf9e307b43b0736c49d162599247c3a`, the same
host, interpreter, input digests and sampling protocol. The study took
14.56 s. Each pair compares the new installed wheel’s prepared graph and
prepared eager execution. [Raw observations](results-after-complexity.json)

| Workload                           | Prepared eager p50 | Prepared graph p50 | Paired median changes |
|------------------------------------|--------------------|--------------------|-----------------------|
| 32 native OHLC rows                | 8.81 µs            | 7.64 µs            | −11.4%, −14.7%        |
| 8,192 raw NumPy OHLC rows          | 114.55 µs          | 110.13 µs          | −3.8%, −1.7%          |
| 1,048,576 rows, BOP and arithmetic | 48.98 ms           | 7.84 ms            | −84.2%, −84.1%        |

The long chain’s median additional resident memory during the call was
17.56 MiB for eager execution and 8.78 MiB for the graph.
Median absolute process peaks were 141.96 MiB and 143.39 MiB.
The repeat Rust allocation test reported 4,194,656 B and 2,097,392 B of peak live
allocation for the same eager and graph workload in the 262,144-row test.

## Reproduce

From a clean checkout of the measured source commit, build a local wheel and
install it into a dedicated CPython 3.13 environment.

```bash
build_dir="$PWD/target/ta-graph-study"
uv venv --python 3.13 "$build_dir/python"
uv pip install --python "$build_dir/python/bin/python" \
  maturin==1.15.0 numpy==2.5.1 pyarrow==24.0.0 typing-extensions==4.16.0
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  "$build_dir/python/bin/maturin" build --release --locked \
  --features legacy-python --interpreter "$build_dir/python/bin/python" \
  --compatibility linux --auditwheel skip --out "$build_dir/wheels"
wheels=("$build_dir"/wheels/*.whl)
uv pip install --no-deps --python "$build_dir/python/bin/python" "${wheels[0]}"
"$build_dir/python/bin/python" - "${wheels[0]}" "$build_dir/build.json" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

from scripts.toolkit import sha256_file, wheel_native_sha256

def run_git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


wheel, output = map(Path, sys.argv[1:])
if run_git("status", "--porcelain"):
    raise SystemExit("expected a clean checkout")
output.write_text(json.dumps({
    "profile": "release",
    "tracked_source_clean": True,
    "source_sha": run_git("rev-parse", "HEAD"),
    "source_tree": run_git("rev-parse", "HEAD^{tree}"),
    "wheel": str(wheel.resolve()),
    "wheel_sha256": sha256_file(wheel),
    "native_sha256": wheel_native_sha256(wheel),
}))
PY
timeout 600s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  TOKIO_WORKER_THREADS=1 PYTHONPATH="$PWD" taskset -c 4 \
  "$build_dir/python/bin/python" \
  .codex/artifacts/analysis/ta-array-prepared-graph/measure.py \
  --build "$build_dir/build.json" > "$build_dir/results.json"
```

Change the logical CPU if CPU 4 is outside the process affinity mask.
The runner checks the installed wheel files, reports paired latency intervals,
and reads Linux process RSS in a separate child per arm and pair. The native
allocator check in the Rust array graph tests measures allocation traffic and
peak live heap separately.
