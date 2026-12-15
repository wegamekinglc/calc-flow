# 验证与复现

## 行为

在 27b03743 上只加 [76bae1a8 的测试](https://github.com/wegamekinglc/calc-flow/commit/76bae1a8)。两个键各 1,301 个周期的所有有效值与空位均正确，随后断言失败，工作线程共写环形缓冲区 2,600 次，期望 78 次。984e428c 还检查最后一行之前每路已写 38 次，避免在检查取消的行循环外回放末窗。另一个测试将两个切片批次与逐行基准逐位比较，覆盖窗口 1、7、65、非零环形起始位置、空值、NaN、正负无穷及带符号零。

从含报告的工作区运行。Rust 用 1.95.0，脚本使用安装了 benchmark 依赖的 CPython 3.13.18，Linux x86-64。测试作用域仅限均线累加、并行通道、分配、恢复、派发和回退。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  state::table::core::mean::tests:: kernel::slab::tests::mean_lanes:: \
  mean_worker_uses_reserved_output_storage \
  finite_mean_pairs_match_scalar_state_across_rebuilds_and_fallbacks \
  native_rolling_checkpoint_restores_pending_rows_at_the_next_watermark \
  checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary
cargo clippy --locked --offline -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
rustfmt --edition 2024 --check --config skip_children=true crates/calc-flow/src/state/table/{core,core/mean}.rs
```

## 准备脚本

从主干已有的三个补丁还原测量脚本，再用[本轮补丁](harness.patch)固定两批输入、线程掩码、内存采样和样本校验。两个计时版本都不会使用 #966 的路由证明。仅诊断扩展含[探针](probe.patch)。原始测量和复算都使用以下准备步骤。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/mean-input-history-20261215"
mkdir -p target
work=$(mktemp -d "$PWD/target/history.XXXXXX")
harness="$work/harness"
mkdir "$harness" "$work/plain" "$work/traced"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize,recovery}.py "$harness/"
patch -s -d "$harness" -p1 < "$root/rolling-mean-buffers-20261214/dispatch.patch"
patch -s -d "$harness" -p1 < "$root/rolling-order-proof-20261214/lag-checks/residency.patch"
patch -s -d "$harness" -p1 < "$root/rolling-finite-mean-20261215/dense-input/stages.patch"
patch -s -d "$harness" -p1 < "$report/harness.patch"
export PYTHONPATH="$harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4 JAX_PLATFORMS=cpu
```

## 离线校验

```bash
HISTORY_TRACE=0 python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
HISTORY_TRACE=1 python3 -P "$harness/summarize.py" "$report/traces.csv" | diff -u "$report/trace_summary.csv" -
python3 -P "$report/trace_mean.py" "$report/traces.csv" | diff -u "$report/batches.csv" -
```

## 构建

无探针基线复用 7c00ef44 的已校验扩展。到主干 27b03743 仅有 PyO3 测试初始化变化。候选与诊断使用同一个 984e428c 源码版本。探针版在独立归档构建，A 禁用输入历史，B 启用输入历史。两侧共用同一个动态库文件。编译时不计入测量预算。

```bash
export CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
for variant in base history probe; do
    ref=984e428c7ec78d192874f825cab0fb6a9517a4aa
    if [ "$variant" = base ]; then ref=7c00ef44f0a43b4277c339abef711dffbb4606b6; fi
    src="$work/$variant-src"
    mkdir "$src" "$work/$variant"
    git archive "$ref" | tar -x -C "$src"
    if [ "$variant" = probe ]; then patch -s -d "$src" -p1 < "$report/probe.patch"; fi
    (
        cd "$src"
        export CARGO_TARGET_DIR="$work/$variant-target"
        cargo build --release --locked -p calc-flow-python -p calc-flow --features calc-flow/benchmark-internals --lib
        cp -r python/calc_flow "$work/$variant/"
        cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$work/$variant/calc_flow/_native.so"
        sha256sum "$work/$variant/calc_flow/_native.so"
    )
done
```

## 测量

原机为 Intel Core i9-13900HX。先核对五个不同物理核及无编译干扰。原机每四秒检查一次，连续五次无编译才开始，测量中每两秒记录负载。以下复现命令发现编译时直接停止。两次调用共享 600 秒预算，均保留预热样本。限核组的子进程自行限制到 20、22。诊断组父进程独用掩码 16，测量子进程仍使用 20、22、24、26，未独占 CPU。

```bash
SECONDS=0
lscpu -e=CPU,CORE
for i in 1 2 3 4 5; do
    if ps -C cargo -C rustc -C clippy-driver -C rust-lld -C cc1 -C cc1plus -C cmake -C ninja -C gmake -o comm=; then exit 1; fi
    if [ "$i" -lt 5 ]; then sleep 4; fi
done
export BASE_SITE="$work/base" CANDIDATE_SITE="$work/history" ROLLING_OUT="$work/plain" HISTORY_TRACE=0
test "$SECONDS" -lt 600
timeout --kill-after=10s "$((600-SECONDS))s" taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
export BASE_SITE="$work/probe" CANDIDATE_SITE="$work/probe" ROLLING_OUT="$work/traced" HISTORY_TRACE=1
test "$SECONDS" -lt 600
timeout --kill-after=10s "$((600-SECONDS))s" taskset -c 16 python3 -P "$harness/measure.py"
```

## 构建和运行记录

| Build     | Revision | Seconds | SHA-256                                                          |
|-----------|----------|---------|------------------------------------------------------------------|
| Base      | 7c00ef44 | 195     | 120ebd284e42549cbbeb951bfc6346844c1e1fc79016503b289f5be8dd6acaae |
| Input     | 984e428c | 240     | 5bfd7e4d5d4ecc8b1bcf1622718e9b8beb6aececa153842a06e3221dbf2b41ba |
| Probe     | 984e428c | 241     | 290f2ede82f9182eb58bb307337b1fe1d44c1637df684fda62de5196c0329127 |

最初把末窗集中回放的两个构建在完成前中止，未测量。修订版分别用两个目标目录并行构建。后续 Clippy 修复只将测试夹具的 Float64Array::from_iter 改为 collect，发布路径不变。

2026 年 12 月 15 日上海时间 22 时 23 分 42 秒开始预检。首次启动的基线安装目录是符号链接，与 smaps 的文件名不符，在预热前终止，产生零条记录。将目录解析为真实路径后继续，沿用原定预算和样本数。22 时 24 分 35 秒开始正式流程，无探针组 28.30 秒，诊断组 18.46 秒，含预检、失败启动、校验与清理共 103 秒。26 个负载快照均未发现编译进程。共享环境不保证独占 CPU。

两个脚本补丁还原的内容已逐文件核对。诊断中 CLOCK_MONOTONIC 记录墙钟，CLOCK_THREAD_CPUTIME_ID 记录回调消耗的线程 CPU，getrusage 记录该线程的缺页和上下文切换。按任务编号关联入队、出队、回调开始和结束。每个线程自己的时钟只能在该线程内相减。选择最后一个结束的回调计算关键任务，不逐项相加多个并行任务的墙钟。trace_mean.py 的批次序号 1 和 2 分别以首批交付和完整拼表为界。无探针样本的 numeric_ns 与 arrow_ns 取自两批水位回调累计值。各阶段按原来的 case、轮次和样本对顺序，将耗时换算为秒传入 summarize.aggregate。诊断阶段按样本先相加两批，再执行相同统计。

## 取消、恢复与回退

使用准备脚本中的 recovery.py，输入两批各 262,144 行。初次核对读到了此前两批各 524,288 行的旧基线记录，行数不同。改用同一脚本执行基线，核对摘要、数值与派发。基线和候选均在 epoch 2 完成持久化，取消后恢复。恢复前后各派发两路 262,080 行。倾斜单均线和双均线另与主干回退摘要核对。以下是独立正确性检查，不计入性能样本。

```bash
export ROLLING_OUT="$work" TOKIO_WORKER_THREADS=2
for build in base history; do
    PYTHONPATH="$work/$build:$PYTHONPATH" taskset -c 20,22 python3 -P "$harness/recovery.py"
    PYTHONPATH="$work/$build:$PYTHONPATH" taskset -c 20,22 python3 -P "$root/rolling-slab-lanes-20261214/fallback.py"
done
```
