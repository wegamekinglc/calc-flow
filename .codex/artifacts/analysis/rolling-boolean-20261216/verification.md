# 复现步骤

环境为 Linux x86-64，Intel Core i9-13900HX，Rust 1.95.0，CPython 3.13.18。基线 847f6f2dfc5671222fa1adcac8793aa0537f0bc1，候选 b540630fc86ea4678fd28827faff4478d5d0b7a5。两次构建共用依赖缓存和锁文件，扩展分开安装。二进制摘要见[执行记录](measurement.txt)。重新编译时路径也会影响摘要。

## 复算报告

在含本报告的仓库根目录用装有 benchmark 依赖的 Python 执行。复用已有的 [Rolling 采样脚本](../rolling-slab-lanes-20261214/measure.py)、[汇总脚本](../rolling-slab-lanes-20261214/summarize.py)及[上轮补丁](../rolling-family-20261216/harness.patch)，本轮的[用例定义](cases.py)同时约束两侧派发。单独复算原始记录无需构建扩展。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
family="$root/rolling-family-20261216"
report="$root/rolling-boolean-20261216"
mkdir -p target
work=$(mktemp -d "$PWD/target/rolling-boolean.XXXXXX")
export harness="$work/replay" ROLLING_OUT="$work/results"
mkdir "$harness" "$ROLLING_OUT"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -d "$harness" -p1 < "$family/harness.patch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu
export PYTHONPATH="$report:$harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
```

## 构建两侧扩展

```bash
export CARGO_TARGET_DIR="$work/build"
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8
export BASE_SITE="$work/base" CANDIDATE_SITE="$work/candidate"
build_rolling_extension() {
    local site="$1" sha="$2"
    mkdir "$site" "$site-src"
    git archive "$sha" | tar -x -C "$site-src"
    (
        cd "$site-src"
        touch crates/calc-flow/src/lib.rs crates/calc-flow-python/src/lib.rs
        cargo build --locked --release -p calc-flow-python -p calc-flow \
            --features calc-flow/benchmark-internals --lib
        grep -F "$PWD/crates/calc-flow/src/lib.rs" "$CARGO_TARGET_DIR/release/libcalc_flow_python.d" >/dev/null
        cp -r python/calc_flow "$site/"
        cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$site/calc_flow/_native.so"
    )
}
build_rolling_extension "$BASE_SITE" 847f6f2dfc5671222fa1adcac8793aa0537f0bc1
build_rolling_extension "$CANDIDATE_SITE" b540630fc86ea4678fd28827faff4478d5d0b7a5
```

## 定向测试

[失败记录](red.txt)包含两个独立复现。会话测试在基线上因未保存的非空列而恢复失败。修改前，求和与求和加计数两组各执行 512 次通用状态更新。修改后每组只在预热和周期重建时执行 48 次。另将两段有偏移的切片与通用循环对照，覆盖不规则实体顺序、空值、大于 2⁵³ 的整数、不同最小有效样本数、计数在前、冻结状态、状态计费和溢出错误。

从候选代码根目录运行以下命令。使用普通用户环境时可去掉 Cargo 的离线参数。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
    kernel::signed_rows_tests:: rolling::state_v3::tests:: rolling::state_codec:: \
    kernel::tests::stream_update_copies kernel::tests::batch_update_preserves \
    kernel::tests::cloned_batch ordered_rolling_history_budget_failure_restores \
    ordered_rolling_budget_failure_restores rolling_history_budget_failure_restores \
    typed_lag_restore columnar_history_compacts_input rolling_scan_retains_history \
    typed_exponential_means_resume_from_columnar_checkpoints \
    ordered_cumulative_mean_restores_seeds native_rolling_checkpoint_restores \
    rolling::tests::incremental_history:: rolling::tests::execution_diagnostics:: \
    rolling::tests::capability_parallel:: kernel::entity_parallel_tests::capabilities:: \
    accumulate::tests::finite_mean_pairs
cargo clippy --locked --offline -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" TOKIO_WORKER_THREADS=2 python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_stream_session.py \
  python/tests/test_symbolic_finance_reference.py::test_rolling_boolean_reductions_ignore_null_samples \
  python/tests/test_symbolic_finance_reference.py::test_positive_window_reductions_ignore_nonpositive_and_missing_values \
  python/tests/test_symbolic_finance_reference.py::test_boolean_windows_skip_nan_numeric_samples \
  python/tests/test_rolling_metrics.py python/tests/test_rolling_numeric_contract.py \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch
```

## 恢复和单线程对照

[恢复验证](recovery.py)在第一批提交检查点后取消任务，从已完成的非终止检查点启动下一作业，验证派发、内容、批次边界和恢复状态。[单线程对照](../rolling-family-20261216/control.py)核对输出和串行派发。复用脚本时用 Python 的 `-P` 选项确保从本次报告目录导入用例。

```bash
PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" TOKIO_WORKER_THREADS=2 \
    taskset -c 20,22 python3 -P "$report/recovery.py" candidate
for arm in base candidate; do
    site="${arm^^}_SITE"
    PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=1 \
        taskset -c 20 python3 -P "$family/control.py" "$arm" > "$work/$arm.jsonl"
done
diff -u "$work/base.jsonl" "$work/candidate.jsonl"
```

## 固定配对测量

使用[上轮隔离检查和计时入口](../rolling-family-20261216/measure.sh)，需有对应的四个独立物理核。计时前检查连续五次无编译负载，采样期间每两秒检查一次。完整样本包含每轮的预热对，统计时剔除预热。

```bash
timeout --kill-after=10s 590s bash "$family/measure.sh" > "$ROLLING_OUT/measurement.txt" 2>&1
cat "$ROLLING_OUT/measurement.txt"
```
