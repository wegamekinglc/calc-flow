# 成组唤醒的复现与验证

## 版本

Linux x86-64，Intel Core i9-13900HX，Rust 1.95.0，CPython 3.13.18。两侧同一份 Cargo.lock，使用相同 release 参数。计时扩展启用 benchmark-internals，不含 #963 的探针和 CPU 亲和性改动。原生文件身份如下。

| Build | Commit   | Build time | SHA-256                                                          |
|-------|----------|------------|------------------------------------------------------------------|
| Base  | 6c08e930 | 183 s      | f6b35b332674ede4c5e9f53af8355b81e9f090f789770e2dfea13481a9c1edac |
| Group | 81d00e7c | 187 s      | 661a99953fbab8070a1eaa578a363fa6c3b19d9f3f8312cf2235042faeea2f98 |

从包含报告的仓库根目录运行，使用已安装 benchmark 依赖的 Python 环境。以下步骤将构建与两份测试安装放在 target 下。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/mean-group-wakeup-20261215"
fixture="$root/rolling-slab-lanes-20261214"
mkdir -p target
work=$(mktemp -d "$PWD/target/grouped-mean.XXXXXX")
harness="$work/harness"
mkdir "$harness" "$work/results"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

只复算已提交样本时，跳到[基准脚本](#基准脚本)。

```bash
export CARGO_TARGET_DIR="$work/build"
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8
build_mean_extension() {
    local name="$1" sha="$2"
    mkdir "$work/$name" "$work/$name-src"
    git archive "$sha" | tar -x -C "$work/$name-src"
    (
        cd "$work/$name-src"
        touch crates/calc-flow/src/lib.rs crates/calc-flow-python/src/lib.rs
        cargo build --locked --release -p calc-flow-python -p calc-flow \
          --features calc-flow/benchmark-internals --lib
        grep -F "$PWD/crates/calc-flow/src/lib.rs" "$CARGO_TARGET_DIR/release/libcalc_flow_python.d" >/dev/null
        cp -r python/calc_flow "$work/$name/"
        cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$work/$name/calc_flow/_native.so"
        sha256sum "$work/$name/calc_flow/_native.so"
    )
}
build_mean_extension base 6c08e9303137f84668367762ddbb86e732074282
build_mean_extension head 81d00e7c9e1558742bebe915e7a010b5d97ecab8
```

## 正确性

原始实现编译新增成组准入测试时报告 E0599。候选通过 39 项 Rust 定向测试。除了单独验证任务数、行数和字节数上限，还验证池内已有负载时不留下部分额度、已取消的池拒绝提交、大池退回逐项提交。周期均线测试检查实际成组次数、逐位输出、检查点冻结、回滚、恢复和重试。挂起时放弃作业的用例在首次和已有状态下验证排空后可重新申请额度。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  runtime::streaming::morsel_pool:: operator::rolling::ordered_stream::tests:: \
  kernel::slab::tests::mean_lanes:: checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary
```

候选通过 5 项 Python 测试。用同一脚本比较两个 release 扩展的[检查点取消与恢复](recovery.json)及[非周期输入和双均线](fallback.json)。两份 JSON 各自逐字节一致。

```bash
TOKIO_WORKER_THREADS=2 PYTHONPATH="$work/head:$PYTHONPATH" python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch
for check in recovery fallback; do
    for arm in base head; do
        ROLLING_OUT="$work" TOKIO_WORKER_THREADS=2 PYTHONPATH="$work/$arm:$fixture:$PYTHONPATH" \
          taskset -c 20,22 python3 -P "$fixture/$check.py" > "$work/$arm-$check.json"
    done
    diff -u "$work/base-$check.json" "$work/head-$check.json"
done
```

## 基准脚本

沿用 [EngineCase](../../../../benchmarks/engine_comparison.py) 和[就绪至完整输出时钟](../../../../benchmarks/engine_stream.py)。先应用已有分派、内存和阶段统计补丁，再应用[双批次补丁](harness.patch)。在另一份脚本目录重放补丁后逐文件核对一致。

```bash
cp "$fixture/"{measure,summarize}.py "$harness/"
patch -s -d "$harness" -p1 < "$root/rolling-mean-buffers-20261214/dispatch.patch"
patch -s -d "$harness" -p1 < "$root/rolling-order-proof-20261214/lag-checks/residency.patch"
patch -s -d "$harness" -p1 < "$root/rolling-finite-mean-20261215/dense-input/stages.patch"
patch -s -d "$harness" -p1 < "$report/harness.patch"
export PYTHONPATH="$harness:$PYTHONPATH"
```

以下命令只复算已有样本，不启动原生作业。

```bash
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
python3 -P "$report/phases.py" "$report/samples.csv" | diff -u "$report/phases.csv" -
```

## 重新测量

普通组的四个逻辑 CPU 分属四个物理核，受限组由脚本限定到 CPU 20、22。先检查环境，预算共 600 秒。测量前连续五次未见其他编译活动才进入子进程。下方命令在发现其他编译时直接退出。

```bash
SECONDS=0
lscpu -e=CPU,CORE
for i in 1 2 3 4 5; do
    if ps -C cargo -C rustc -C clippy-driver -C rust-lld -C cc1 -C cc1plus -C cmake -C ninja -C gmake -o comm=; then
        echo 'Concurrent build detected' >&2
        exit 1
    fi
    if [ "$i" -lt 5 ]; then sleep 4; fi
done
remaining=$((600 - SECONDS))
test "$remaining" -gt 0
export BASE_SITE="$work/base" CANDIDATE_SITE="$work/head" ROLLING_OUT="$work/results"
timeout --kill-after=10s "${remaining}s" taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
python3 -P "$harness/summarize.py" "$ROLLING_OUT/samples.csv"
python3 -P "$report/phases.py" "$ROLLING_OUT/samples.csv"
```

每个进程校验加载路径、CPU 亲和性和 Tokio 线程数。输入在计时前合并分块，并核对每个 Data 携带一批完整数据。普通托管作业从空状态开始。推入首批及其水位后，等接收端交付再推入下一批及其水位。主指标包含首批工作线程启动，截止到两批输出拼表完成。编译计划和启动源到就绪在时钟之前，输出验证、EOF 和作业结束在时钟之后。CPU 和 RSS 由现有脚本采集，RSS 为整个进程的峰值。

[分阶段脚本](phases.py)复用主脚本的样本验证和配对算法。first 是 started_ns 到 first_done_ns，next 是 first_done_ns 到 ended_ns。numeric 与 arrow 取滚动算子水位回调的 numeric_ns 和 arrow_ns，是两批的累计阶段计时。两类区间有重叠，不可把阶段时间和交付时间相加。阶段时钟只用于诊断，判定依据是整体交付。预热为 pair 0，正式样本按 case、threads、round、pair 对齐两侧。每组每轮交替 AB 与 BA，第二轮顺序相反。每轮 10 对，区间名义覆盖率为 97.85%。

## 静态检查与集成边界

Rust 改动文件通过 rustfmt，基准脚本和统计脚本通过 Ruff。针对候选单独运行下方命令，主干未改动的三个文件报告五处错误。datafusion_join/execution.rs 有一处单模式匹配和两处可省略生命周期，operator/late_output/plan.rs 使用 repeat().take()，runtime/streaming/operator_task.rs 中 receive_ready 超长。

```bash
cargo clippy --locked --offline -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
```

用 git merge-tree --write-tree 将候选 81d00e7c 与 [#960](https://github.com/wegamekinglc/calc-flow/pull/960) 的 d4db2d69809a21fbee7df55199dccaada2156058 组合，在独立归档中运行同一条 Clippy 命令通过。组合树为 4744f41dde4235ead257c1249438ec14a7613871。性能基准和候选均未引入 #960，不能把临时组合的通过结果计为当前分支 CI 已通过。
