# 最终组合的验证与复现

## 版本和环境

两侧使用同一份 Cargo.lock、系统分配器和普通 release 配置。实际运行环境为 Linux x86-64、Intel Core i9-13900HX、Rust 1.95.0、CPython 3.13.18。没有设置逐任务探针、替代分配器或工作线程绑核。

基线是 44c650229ad2ed6834a369812ce98b5d4071211e。复用 8e3876bbd21600c0302ff7757b6c598bcfa47cb5 的已校验扩展，两个提交之间仅修改了 python/tests/test_stream_results.py。B 对应 5b3b8ba15b87dd741e0e3dbb6a43f96c2e71631f 的组合实现。下方按实际编译的版本复现。构建路径和依赖缓存可能影响二进制摘要。

从包含报告的仓库根目录运行，使用已安装 benchmark 依赖的 Python 环境。以下步骤将构建与两份测试安装放在 target 下。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/stream-scale-final-20261216"
fixture="$root/rolling-slab-lanes-20261214"
mkdir -p target
work=$(mktemp -d "$PWD/target/scale-final.XXXXXX")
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
build_mean_extension base 8e3876bbd21600c0302ff7757b6c598bcfa47cb5
build_mean_extension head 5b3b8ba15b87dd741e0e3dbb6a43f96c2e71631f
```

## 组合测试

先把原有实现和测试放在同一分支上，并对分组准入和定宽合并补充细分任务测试。两个集成断言在修复前都失败。两线程池收到四份任务时拒绝成组提交，触发 `the full split fits`。输出合并收到八份任务时进入 `mean dispatch uses two or four lanes` 的不可达分支。组合实现把成组上限适配到每个工作线程两份任务，并以固定宽度合并两份、四份和八份结果。检查每一行和预留输出缓冲区地址，另覆盖让出期间另一方领取队首的情况。

在组合代码版本的仓库根目录执行下列检查。Rust 测试覆盖配额、取消、错误、键周期复用、切片、空值、非有限值、顺序、事务回滚与检查点恢复。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
    runtime::streaming::morsel_pool:: kernel::slab::tests::mean_lanes:: \
    kernel::slab::mean::tests:: state::table::core::mean::tests:: \
    operator::rolling::ordered_stream::tests:: mean_worker_uses_reserved \
    rolling::tests::execution_diagnostics:: rolling::kernel::tests::periodic_ \
    stream_order_proof redundant_stream_order repeated_utf8_routing \
    checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary \
    ordered_rolling_history_budget_failure_restores_records_for_retry \
    ordered_rolling_budget_failure_restores_partially_closed_record \
    native_rolling_checkpoint_restores_pending_rows_at_the_next_watermark \
    pending_window_records_validate_finality_once
cargo clippy --locked --offline -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
git diff --name-only 44c65022 5b3b8ba1 -- crates | xargs rustfmt --edition 2024 --check --config skip_children=true
```

## 基准脚本

沿用 [EngineCase](../../../../benchmarks/engine_comparison.py) 和[就绪至完整输出时钟](../../../../benchmarks/engine_stream.py)，依次应用分派、内存、分阶段计时以及本轮[双批次补丁](harness.patch)。安装目录和构建变量沿用上文。

```bash
cp "$fixture/"{measure,summarize,recovery}.py "$harness/"
patch -s -d "$harness" -p1 < "$root/rolling-mean-buffers-20261214/dispatch.patch"
patch -s -d "$harness" -p1 < "$root/rolling-order-proof-20261214/lag-checks/residency.patch"
patch -s -d "$harness" -p1 < "$root/rolling-finite-mean-20261215/dense-input/stages.patch"
patch -s -d "$harness" -p1 < "$report/harness.patch"
export PYTHONPATH="$harness:$PYTHONPATH"
```

以下两条命令只需已提交数据，不启动原生作业。

```bash
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
python3 -P "$report/phases.py" "$report/samples.csv" | diff -u "$report/phases.csv" -
```

### Python 与恢复检查

两组使用 1,048,576 行，每批 524,288 行。取消发生在已持久化的非终止检查点之后。恢复前后各有 524,224 行并行处理。比较两侧有序摘要、数值、派发和恢复位置。另检查非周期和双均线的[回退结果](fallback.json)。任务计数不代表实际参与的线程数，也不能证明每批都完成成组准入或触发让出。

```bash
TOKIO_WORKER_THREADS=2 PYTHONPATH="$work/head:$PYTHONPATH" python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch
for arm in base head; do
    (
        export ROLLING_OUT="$work" PYTHONPATH="$work/$arm:$PYTHONPATH"
        TOKIO_WORKER_THREADS=4 taskset -c 20,22,24,26 python3 -P "$harness/recovery.py"
        export TOKIO_WORKER_THREADS=2
        taskset -c 20,22 python3 -P "$harness/recovery.py"
        taskset -c 20,22 python3 -P "$fixture/fallback.py"
    )
done
```

## 计时

本次沿用 #965 的固定五组基准和顺序。先检查物理核。计时脚本在预检期间每四秒检查一次，连续五次没有编译后才启动。单次脚本给预检设置了 490 秒上限，给运行、统计与退出预留约 110 秒。实际预检分两段完成，总计时从第一次预检开始，详见[采样记录](#采样记录)。随后每两秒记录负载，若检出编译则停止。命令中的 CPU 编号对应原机。

```bash
lscpu -e=CPU,CORE
export BASE_SITE="$work/base" CANDIDATE_SITE="$work/head" ROLLING_OUT="$work/results"
export harness report
timeout --kill-after=10s 590s bash "$report/measure.sh"
```

每个进程校验加载路径、CPU 亲和性和 Tokio 线程数。输入在计时前合并分块，并核对每个 Data 携带一批完整数据。普通托管作业从空状态开始。推入首批及其水位后，等接收端交付再推入下一批及其水位。主指标包含首批工作线程启动，截止到两批输出拼表完成。编译计划和启动源到就绪在时钟之前，输出验证、EOF 和作业结束在时钟之后。CPU 和 RSS 由现有脚本采集，RSS 为整个进程的峰值。

[分阶段脚本](phases.py)复用主脚本的样本验证和配对算法。first 是 started_ns 到 first_done_ns，next 是 first_done_ns 到 ended_ns。numeric 与 arrow 取滚动算子水位回调的 numeric_ns 和 arrow_ns，是两批的累计阶段计时。两类区间有重叠，不可把阶段时间和交付时间相加。阶段时钟只用于诊断，判定依据是整体交付。预热为 pair 0，正式样本按 case、threads、round、pair 对齐两侧。每组每轮交替 AB 与 BA，第二轮顺序相反。每轮 10 对，区间名义覆盖率为 97.85%。

## 本机验证记录

两侧的原生扩展均启用 benchmark-internals，使用普通分配器和同一套 release 参数。A 用时取自原构建。B 从启动构建到放入独立安装目录并校验摘要耗时 641 秒，超过原估计。编译期间还有本地定向测试、静态检查与同机其他构建。构建时间单列。

| Build | Commit   | Seconds | SHA-256                                                          |
|-------|----------|---------|------------------------------------------------------------------|
| Base  | 8e3876bb | 202     | d74372e26998e5a50de8d8c79eecde25c0f6b3a62378203a2833c828086d4ee3 |
| All   | 5b3b8ba1 | 641     | a61bcabbeab1f5dd2186eb13bfed1fcd07f95e8c8dd6578ec9c416c3c36f549b |

[检查点记录](recovery.json)中，限双核与四核的基线及组合均在 epoch 2 完成检查点并从该点恢复。四组完整输出均为 1,048,576 行，摘要一致。组合每批的派发数依次为 4 和 8。Python 的五项指标与恢复测试通过。Rust 格式、核心库 Clippy 和脚本 Ruff 检查通过。未在本机运行全仓测试或容器覆盖率。

[集成测试记录](tests.txt)包含两次预期失败的断言以及修复后的 80 项 Rust 测试和 5 项 Python 测试。修复后没有失败或忽略的定向测试。Rust 测试二进制从 00:53:32 开始构建，01:11:41 运行结束，测试本身用时 3.93 秒。Python 测试用时 4.55 秒。

## 采样记录

[预检与计时日志](measurement.txt)保留了完整的两段预检。第一段在第 491 秒首次观察到构建进程数为零，此时脚本内为计时预留时间的 490 秒限制触发，尚未创建样本文件或启动被测进程。确认环境已空闲后，在原定 600 秒总预算内继续预检。01:20:06 再次核对扩展摘要及 CPU 掩码，外层超时缩短到 92 秒，另留 10 秒清理。五次连续检查均无编译后，01:20:22 启动采样进程，按计划执行每组两轮配对。没有增加、替换或筛掉任何样本。

本次性能测量于 2026-12-16T01:11:48+08:00 开始，2026-12-16T01:21:15+08:00 完成，含预检约 514 秒在内共约 567 秒。[预检](preflight.csv)最后五次和[计时过程](load.csv)的 26 个观测点均没有检出在运行的编译任务。负载记录为定期观察，不能排除其他系统活动。

五组共 220 次执行，其中 20 次预热只校验结果，200 次用于正式比较。所有执行通过行序、结构、空值、数值、交付次数、并行分派及 CPU 用量校验，最大绝对误差为 2.84e-14。逐条核对采样日志与 CSV，并按组比对 #965 的有序输出摘要，全部一致。

使用上文两条离线复算命令从原始样本重新生成五组端到端统计和二十组阶段统计，均与提交的 CSV 逐字节一致。
