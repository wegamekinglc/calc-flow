# Prepared native array graph evidence

A single installed ABI3 wheel supplies both arms. The eager arm uses prepared
TA-Lib indicators with the same immutable owners and releases the previous
arithmetic result at each assignment. The prepared graph takes all bindings
in one call, executes the same declared graph in Rust, and exports the same
Arrow results. The [measurement plan](measurement-plan.md) fixes the three
workloads and sample counts.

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
