# 在隔离目录复现

以下命令从包含本目录的仓库根目录执行，需有两次提交的 Git 对象、Rust 1.95.0、带 benchmark 依赖的 CPython 3.13，以及可用的 Linux 逻辑 CPU 2、4、6、8。实测版本见原始记录。两侧共用同一源码路径与 Cargo 配置，替换前先保存基线扩展模块。所有本地构建和 Arrow 临时文件均留在 target 下。

实测时的本地提交是 `24d39bb8`。GitHub 发布提交 `7fe8bdf8` 与它的 Git 文件树完全一致，提交元数据不同。下方使用已发布的提交并核对文件树，原始记录保留实测时的本地提交号。

原始测量脚本保存在 `a60049e3`。后续提交拆分了进程启动、结果校验和输出参数，保留原始样本与 `samples/host.json` 中的校验值。下面的命令先取出原版脚本并核对哈希。若要检查重构后的脚本，可以将最后一行的 `$T/measured/run.py` 换为 `$D/run.py`。

```bash
set -euo pipefail
export D="$PWD/.codex/artifacts/analysis/batch-engine-implementation-20261214"
mkdir -p target
export T="$(mktemp -d "$PWD/target/reproduce-batch-XXXXXX")"
export CARGO_TARGET_DIR="$T/build" CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0
export PYO3_PYTHON="$(command -v python3.13)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
git rev-parse b7168b4f032af4302ac62fa90b62b00b3ac46371^{commit} > "$T/base.sha"
git rev-parse 7fe8bdf8aabf49bf9b402c70b42b06d073752bee^{commit} > "$T/candidate.sha"
test "$(git rev-parse "$(cat "$T/candidate.sha")^{tree}")" = 65d7727c4f814e963b72ef22c1c92f6508897af1
mkdir "$T/measured"
git archive a60049e384fbf9f235101393ced645048575e71b:.codex/artifacts/analysis/batch-engine-implementation-20261214 \
    plan.md run.py worker.py | tar -x -C "$T/measured"
"$PYO3_PYTHON" - "$T/measured" "$D/samples/host.json" <<'PYTHON'
import hashlib
import json
import sys
from pathlib import Path

for name, expected in json.loads(Path(sys.argv[2]).read_text())["files"].items():
    contents = (Path(sys.argv[1]) / name).read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise SystemExit(f"Hash mismatch for {name}")
PYTHON
for arm in base candidate
do
    mkdir "$T/$arm" "$T/src"
    git archive "$(cat "$T/$arm.sha")" | tar -x -C "$T/src"
    (
        cd "$T/src"
        touch crates/calc-flow/src/lib.rs crates/calc-flow-python/src/lib.rs
        cargo build --release --locked -p calc-flow-python -p calc-flow \
            --features calc-flow/benchmark-internals --lib
        cp -r python/calc_flow "$T/$arm/"
        cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$T/$arm/calc_flow/_native.so"
    )
    PYTHONPATH="$T/$arm:$PYTHONPATH" "$PYO3_PYTHON" -P "$D/parity.py" > "$T/parity-$arm.json"
    if [ "$arm" = base ]
    then
        mv "$T/src" "$T/base-src"
    fi
done
"$PYO3_PYTHON" - "$T" <<'PY'
import json
import sys
from pathlib import Path
a, b = [json.loads((Path(sys.argv[1])/f"parity-{arm}.json").read_text())
        for arm in ("base", "candidate")]
assert a["sha256"] != b["sha256"] and a["cases"] == b["cases"]
PY
cd "$T/src"
cargo test --locked -p calc-flow --features benchmark-internals --lib -- \
    operator::cross_section::tests:: datafusion::datafusion_join:: \
    datafusion_rolling::shared_rows_tests::
PYTHONPATH="$T/candidate:$PYTHONPATH" "$PYO3_PYTHON" -P -m pytest -p no:cacheprovider -q \
    python/tests/test_batch_ordered_sql.py python/tests/test_batch_query_templates.py \
    python/tests/test_symbolic_lowering_cross_section.py::test_cross_section_lowering_compiles_and_executes_in_batch_mode \
    python/tests/test_symbolic_lowering_cross_section.py::test_grouped_features_execute_with_partition_ties_and_missing_values \
    python/tests/test_symbolic_lowering_cross_section.py::test_rolling_outputs_feed_the_cross_section_stage \
    python/tests/test_sql_pipeline.py::test_sql_and_expression_pipeline_executes_in_one_graph \
    python/tests/test_sql_pipeline.py::test_sql_output_requires_new_ordering_before_temporal_expressions
timeout -k 5s 575s "$PYO3_PYTHON" -P "$T/measured/run.py"
```

[run.py](run.py) 按[预先计划](plan.md)执行五项配对，每次从空的结果目录开始，结果写入 `$T/results`。它调用仓库的计时比较函数。RSS 也用相同的配对函数，此时统计字段的单位为字节。CPU 时间、墙钟时间以纳秒保存。每对记录的键顺序就是执行顺序。[worker.py](worker.py) 在单独进程核对动态库 SHA-256、输入摘要和资源配置，计时后按原协议校验。单样本内存使用 Linux `clear_refs=5` 重置高水位，只重置该进程的峰值计数。读到执行峰值之后才把结果暂存为 IPC，释放输出并重新打开相同数据做全量校验，因此释放后的 RSS 还包含 IPC 写入器可能保留的分配。

这里通过独立导入目录加载两份 release 扩展。工作目录、编译缓存及链接路径会影响二进制摘要。复现时应核对源码、依赖、编译参数及实际加载的文件，不要求另一台机器产生相同二进制摘要。

性能测量对应 `24d39bb8`。随报告提交的修改还固定了单线程 ASOF 取消测试的调度顺序，发布构建不包含该测试。要重放这两项最终测试，在包含报告的仓库根目录使用同一工具链执行以下命令。

```bash
cargo test --locked -p calc-flow --features benchmark-internals --lib -- \
    datafusion::datafusion_join::ordered_tests::ordered_serial
```
