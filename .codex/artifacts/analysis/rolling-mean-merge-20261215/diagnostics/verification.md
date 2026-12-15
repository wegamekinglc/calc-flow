# 诊断复现

在 139a53e636ec4a9822165da2e44e3d7126754d1d 的独立源码归档中应用 [Linux 诊断补丁](probe.patch)。补丁只服务于这次单作业实验。每组每轮每侧各启动一个进程，顺序执行一次预热和十次正式采样。它为 benchmark-internals 启用 nix 的 resource 功能，并在测试扩展上添加重置和读取接口。PR 的常规构建不会编译补丁。使用 Linux x86-64、Intel Core i9-13900HX、4 KiB 页、Rust 1.95.0、CPython 3.13.18。Cargo release 构建 233 秒，原生库 SHA-256 为 `2a142da831217bda0e86374a5e0d955bc2f8ac506af405bab54802e05525b32d`。

## 构建与执行

从包含本报告的仓库根目录开始。使用已安装 benchmark 依赖的 Python 环境，保证 python3 -P 可以导入依赖。下面将计时扩展安装在 target 内，使用[原始脚本](../../rolling-slab-lanes-20261214/measure.py)和[分阶段测量步骤](../../rolling-finite-mean-20261215/dense-input/verification.md#复算与测量)的三个补丁，最后应用[本轮补丁](harness.patch)。脚本校验 CPU 亲和性与线程数、加载路径、实际分派和交替次序。运行前应确认 CPU 编号和物理核对应。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/rolling-mean-merge-20261215/diagnostics"
mkdir -p target
scratch=$(mktemp -d "$PWD/target/mean-diagnostic.XXXXXX")
mkdir "$scratch"/{src,site,harness,results}
git archive 139a53e636ec4a9822165da2e44e3d7126754d1d | tar -x -C "$scratch/src"
export CARGO_TARGET_DIR="$scratch/build"
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8
(
    cd "$scratch/src"
    patch -s -p1 < "$report/probe.patch"
    cargo build --locked --release -p calc-flow-python -p calc-flow \
      --features calc-flow/benchmark-internals --lib
    cp -r python/calc_flow "$scratch/site/"
    cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$scratch/site/calc_flow/_native.so"
)
harness="$scratch/harness"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -s -d "$harness" -p1 < "$root/rolling-mean-buffers-20261214/dispatch.patch"
patch -s -d "$harness" -p1 < "$root/rolling-order-proof-20261214/lag-checks/residency.patch"
patch -s -d "$harness" -p1 < "$root/rolling-finite-mean-20261215/dense-input/stages.patch"
patch -s -d "$harness" -p1 < "$report/harness.patch"
export BASE_SITE="$scratch/site" CANDIDATE_SITE="$scratch/site"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu ROLLING_OUT="$scratch/results"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
timeout --kill-after=10s 600s taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
python3 -P "$harness/summarize.py" "$ROLLING_OUT/samples.csv"
```

## 重算已提交结果

只需准备上面的 harness 和 PYTHONPATH。以下命令不启动原生作业。

```bash
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
python3 -P "$report/analyze.py" | diff -u "$report/phases.csv" -
```

[分析脚本](analyze.py)读取上一级已提交的摘要作对照，检查每次输出的行数和批数。trace 列为 JSON，依次记录事件名称、编号、单调时钟纳秒、线程 CPU 纳秒、轻微缺页、重大缺页、非自愿切换、自愿切换和线程标识。按任务票号配对 queued、dequeued、start、end。private 与 reserved 使用从零开始的分区编号。各阶段差值要求起止处于同一线程，仅跨线程的墙钟差使用系统单调时钟。脚本检查重复、缺失、乱序和线程计数倒退。

探针在时钟读取后将记录写入一个预留 64 项的进程内数组，完成计时后才生成 JSON。记录锁、系统调用和记录点本身有开销，尤其是队列锁内的观测。阶段时间只用于定位本次测量的开销。两侧均有探针，结论不可直接替代未插桩 PR 的验收结果。工作线程开始到结束的区间还包含工作回调开销。最后一个回调结束至算子恢复包括结果交接和 Tokio 调度，不能直接等同于调度器等待。

## 任务边界与复算细节

原始记录还包含均线结果安装之后才入队的其他任务，每条记录恰有两个。初版分析要求只有均线任务，在首条预热数据上报错。更正后的脚本仍检查所有事件的唯一性和各任务内部顺序。仅将入队时间严格晚于 installed 的完整任务记入 other_jobs，不纳入均线阶段统计。其余任务必须恰好等于计划路数，且从入队到回调结束都位于 dispatch 与 resumed 之间。没有删除原始记录或改动端到端计时。

对照测试覆盖了有效的后续任务和相邻但不重叠的回调，还检查了重复、缺失、时间倒退或跨过安装边界的任务会被拒绝。peak_callbacks 在每个回调起点统计满足 start ≤ t < end 的回调数，取最大值。submitted_before_first_end 按入队时间严格早于首个 end 的票号计数。worker_threads 统计工作回调的线程标识去重数量。

按 case、threads、round、pair、arm 连接两个 CSV，仅用 pair 大于零的记录计算正文统计。每组每侧按原顺序保留两轮。用 statistics.median 取中位数，用 scripts.benchmark_suite.report.linear_percentile(values, 0.95) 求 p95。输出相关时间为每行 reserve_ns、touch_ns、merge_ns 的和。每轮分别按 pair 对齐 A 与 B 后调用同一模块的 paired_round，正文列出 low 和 high。off 取 worker_ns 减 worker_cpu_ns。前两项均按原始纳秒先做运算，再转换单位。
