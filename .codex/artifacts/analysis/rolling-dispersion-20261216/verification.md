# 复现步骤

环境为 Linux x86-64，Intel Core i9-13900HX，Rust 1.95.0，CPython 3.13.18。基线 847f6f2dfc5671222fa1adcac8793aa0537f0bc1，候选 1bfc3fa623358ad5176603800e3e4f74d5dfa77c。两次构建共用依赖缓存和锁文件，扩展分开安装。二进制摘要见[执行记录](measurement.txt)。重新编译时路径也会影响摘要。

## 复算报告

在含本报告的仓库根目录用装有 benchmark 依赖的 Python 执行。复用已有的 [Rolling 采样脚本](../rolling-slab-lanes-20261214/measure.py)、[汇总脚本](../rolling-slab-lanes-20261214/summarize.py)及[上轮补丁](../rolling-family-20261216/harness.patch)，本轮的[用例定义](cases.py)同时约束两侧派发。单独复算原始记录无需构建扩展。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
family="$root/rolling-family-20261216"
report="$root/rolling-dispersion-20261216"
mkdir -p target
work=$(mktemp -d "$PWD/target/rolling-dispersion.XXXXXX")
export harness="$work/replay" ROLLING_OUT="$work/results"
mkdir "$harness" "$ROLLING_OUT"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -d "$harness" -p1 < "$family/harness.patch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu
export PYTHONPATH="$report:$harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
for result in "$report/initial" "$report"; do
    python3 -P "$harness/summarize.py" "$result/samples.csv" | diff -u "$result/summary.csv" -
done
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
build_rolling_extension "$CANDIDATE_SITE" 1bfc3fa623358ad5176603800e3e4f74d5dfa77c
```

## 定向测试

[失败记录](red.txt)来自 a2efa004 和 66f1c718。修改前，201 行无空值切片触发 201 次通用读取，两次调用为两个实体记录 40 个槽位。修改后，通用读取限于首轮两行，回滚保留两个首轮槽位和两个整页记录。冻结期间的末行失败、重试、部分尾批、切片偏移、空值、两种 NaN 策略、正负无穷、负零及大偏移数值均有专项覆盖。第二版有限数值替换测试在首版中观测到方差快速路径命中为零。修改后逐步比较包括补偿误差在内的全部 layout-7 字段，并确认失去有效精度时先回退再重建。

[首版结果](initial/README.md)与本版独立统计。复现首版时将候选提交替换为 9dc4f3d0b08b140c798f3765bfe2f54cdb7318c9，限时 590 秒。首版测量遇到后台编译后分段完成，计时入口的两次调用分别保留前两个完整组及剩余三组，按原始顺序拼接并核对全部样本。第二版预留最多 508 秒执行，10 秒清理。

从候选代码根目录运行以下命令。使用普通用户环境时可去掉 Cargo 的离线参数。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
    accumulate:: kernel::slab:: kernel::entity_parallel_tests:: state::table::core::periodic:: \
    runtime::streaming::runner::entity_work_tests:: \
    operator::rolling::ordered_stream::tests:: rolling::tests::execution_diagnostics:: \
    state::table::page_tests:: rolling::tests::capability_parallel:: \
    ordered_rolling_history_budget_failure_restores_records_for_retry \
    ordered_rolling_budget_failure_restores_partially_closed_record \
    native_rolling_checkpoint_restores_pending_rows_at_the_next_watermark
cargo clippy --locked --offline -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" TOKIO_WORKER_THREADS=2 python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py python/tests/test_rolling_numeric_contract.py \
  python/tests/test_native_table_indicators.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch
```

## 恢复和单线程对照

[恢复验证](recovery.py)在第一批提交检查点后取消任务，从已完成的非终止检查点启动下一作业，验证派发、内容、批次边界和恢复状态。[单线程对照](../rolling-family-20261216/control.py)核对输出和串行派发。复用脚本时用 Python 的 `-P` 选项确保从本次报告目录导入用例。

```bash
for arm in base candidate; do
    site="${arm^^}_SITE"
    PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=2 \
        taskset -c 20,22 python3 -P "$report/recovery.py" "$arm"
done
PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" TOKIO_WORKER_THREADS=1 \
    taskset -c 20 python3 -P "$family/control.py" candidate
```

## 固定配对测量

使用[上轮隔离检查和计时入口](../rolling-family-20261216/measure.sh)，需有对应的四个独立物理核。计时前检查连续五次无编译负载，采样期间每两秒检查一次。完整样本包含每轮的预热对，统计时剔除预热。

```bash
timeout --kill-after=10s 508s bash "$family/measure.sh" > "$ROLLING_OUT/measurement.txt" 2>&1
cat "$ROLLING_OUT/measurement.txt"
```
