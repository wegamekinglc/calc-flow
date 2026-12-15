# Rolling 多线程验证与复现

## 环境与实现

A 为主干 44c650229ad2ed6834a369812ce98b5d4071211e。复用从 8e3876bbd21600c0302ff7757b6c598bcfa47cb5 构建的基线扩展。两提交之间只有 `python/tests/test_stream_results.py` 变动。B 为 f287283616c2dc5f57e6cd0f499a1d984b1028cc。Linux x86-64，Intel Core i9-13900HX，Rust 1.95.0，CPython 3.13.18。两侧使用同一锁文件、系统分配器和 release 设置。构建与定向测试单列，未计入性能样本。二进制摘要见[执行记录](measurement.txt)，构建路径会影响摘要。

构建和测试单独记录在[结果页](README.md)。构建与 Clippy 同时进行。正式样本另有编译负载检查。

## 评审后变动

性能样本固定对应 f2872836。评审时按两条复杂度意见拆分了临时内存计费函数，增加零任务数、首批宽度超过总行数和整数溢出断言。窗口更新、工作线程派发条件、结果合并和状态保存均未再改动。对两个版本中的输出字节计算函数做独立比对，17 个行数边界、131 个首周期宽度取值和 6 个任务数取值的 13,362 次结果均一致。未对重构另做计时。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
    kernel::slab::periodic:: kernel::slab::tests::mean_lanes::
```

## 复用测试脚本

在含本报告的仓库根目录使用已装 benchmark 依赖的 Python 运行。把原有 [Rolling 配对脚本](../rolling-slab-lanes-20261214/measure.py) 和[统计脚本](../rolling-slab-lanes-20261214/summarize.py) 复制到临时目录，用[补丁](harness.patch)替换夹具、线程数和派发校验。配对顺序、计时、指纹和资源验证沿用原实现。对照检查发现收集端已写入全部结果时，后台的批数指标仍可能少一批。正式采样前已将批次数改为收集端实际写入的 Arrow 表数。仍然核对预定批数、总行数、顺序和完整输出。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/rolling-family-20261216"
mkdir -p target
work=$(mktemp -d "$PWD/target/rolling-family.XXXXXX")
export harness="$work/replay" ROLLING_OUT="$work/results"
mkdir "$harness" "$ROLLING_OUT"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -d "$harness" -p1 < "$report/harness.patch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu
export PYTHONPATH="$report:$harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
```

## 构建

以上命令复算修正版。复算首版需要该提交自身的派发断言和恢复脚本，执行以下可选步骤。要重新构建首版，使用 5aa7d9902ecb220615d7c44896b9bf2440d72afe 作为候选哈希，切换至该版本的脚本目录和 PYTHONPATH，首版限时 590 秒。

```bash
initial="$work/initial"
mkdir "$initial" "$initial/replay"
git archive 5aa7d9902ecb220615d7c44896b9bf2440d72afe .codex/artifacts/analysis/rolling-family-20261216 \
    | tar -x -C "$initial"
original="$initial/.codex/artifacts/analysis/rolling-family-20261216"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$initial/replay/"
patch -d "$initial/replay" -p1 < "$original/harness.patch"
PYTHONPATH="$original:$initial/replay:$PYTHONPATH" \
    python3 -P "$initial/replay/summarize.py" "$report/initial/samples.csv" \
    | diff -u "$report/initial/summary.csv" -
```

重新测量修正版时接着构建两个隔离的测试安装。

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
build_rolling_extension "$BASE_SITE" 8e3876bbd21600c0302ff7757b6c598bcfa47cb5
build_rolling_extension "$CANDIDATE_SITE" f287283616c2dc5f57e6cd0f499a1d984b1028cc
```

## 定向验证

[初次失败](red.txt)对应 d5f9921c 的三项用例。基线在数值、共享窗口和 MACD 上分别派发零个任务，预期为 2、4 和 2。候选测试另检查冻结期回滚、解冻后持久化内容和恢复后的下一批输出。下列命令从候选源码根目录运行。

第一次恢复检查发现 `ts.macd` 编译为两个 EWMA 的差值，只有原生组件的实现无法命中该表达式。首版保留了原基准表达式，接入原有类型化状态的并行调度。两组 MACD 确认回退后，修正版撤销这两条新增路径，派发断言改为零。用首版正式记录检查新断言时分别观察到 2 和 50 个任务，符合预期失败。后续比较持久化内容时还发现冻结页写时复制会把 32 个槽位缩短到 31 个，增长后的计费大小与恢复页不符。保留原容量后，冻结取样和串行状态逐字节一致。详见[失败记录](red.txt)和[最终测试](tests.txt)。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
    kernel::slab:: kernel::entity_parallel_tests:: state::table::core::periodic:: \
    runtime::streaming::runner::entity_work_tests:: \
    operator::rolling::ordered_stream::tests:: rolling::tests::execution_diagnostics:: \
    state::table::page_tests:: rolling::tests::capability_parallel:: \
    ordered_rolling_history_budget_failure_restores_records_for_retry \
    ordered_rolling_budget_failure_restores_partially_closed_record \
    native_rolling_checkpoint_restores_pending_rows_at_the_next_watermark
cargo clippy --locked --offline -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
export PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH"
TOKIO_WORKER_THREADS=2 python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py python/tests/test_rolling_numeric_contract.py \
  python/tests/test_native_macd_workflows.py python/tests/test_native_table_indicators.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch
```

[对照检查](control.py)逐项核对输出模式、序号、空值和独立参考结果，并要求未派发并行计算。[恢复检查](recovery.py)在第一批完成持久化后取消原作业，从已完成的非终止检查点重新启动。比对每个阶段的实际派发、回放后的输出及内容指纹。修正版只有多窗口场景与基线派发数不同。

```bash
for arm in base candidate; do
    site="${arm^^}_SITE"
    for n in 1 2; do
        PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=$n \
            python3 -P "$report/control.py" "$arm"
    done > "$work/$arm-control.jsonl"
    PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=2 taskset -c 20,22 \
        python3 -P "$report/recovery.py" "$arm" > "$work/$arm-recovery.jsonl"
done
cmp "$work/base-control.jsonl" "$work/candidate-control.jsonl"
python3 -P - "$work" <<'PY'
import json
import sys
from pathlib import Path
def outputs(arm):
    source = Path(sys.argv[1]) / (arm + "-recovery.jsonl")
    return [[r[k] for k in ("case", "rows", "digest", "max_error")]
            for r in map(json.loads, source.read_text().splitlines())]
a, b = outputs("base"), outputs("candidate")
assert len(a) == 3 and a == b
PY
```

## 性能测量

要求 Linux 上的四个目标 CPU 分属不同物理核且没有编译负载。首版和修正版按[初始计划](plan.md)和[修正计划](correction.md)各运行一次。`samples.csv` 中 pair 为零的记录是预热。

```bash
timeout --kill-after=10s 485s bash "$report/measure.sh" > "$ROLLING_OUT/measurement.txt" 2>&1
cat "$ROLLING_OUT/summary.csv"
```
