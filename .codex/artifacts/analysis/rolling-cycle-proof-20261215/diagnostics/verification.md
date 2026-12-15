# 复现同一扩展的路由诊断

## 构建标识

在 Intel Core i9-13900HX、Linux x86-64、Rust 1.95.0、CPython 3.13.18 上运行。使用 09994d606debde81621b62690fd1856ec563edd6 和[临时诊断补丁](probe.patch)构建一次，用时 225 秒。原生文件的 SHA-256 为 `c00ad48deb082d00cac797c9bc63d11c917abfac36e05d0e2088b79f67c2db8d`。后续 bf3e7647 只处理分页恢复和同步会话的证明清理，计时路径不经过这两个入口。

从包含报告的仓库根目录使用安装好基准依赖的 Python 环境。只复算结果时，准备脚本后直接运行第二段命令。父目录[原始比较](../verification.md)的三个脚本来自滚动均线基准和已有补丁。这里保留两个补丁的叠加顺序，已核对重放后的文件与计时脚本一致。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/rolling-cycle-proof-20261215"
diag="$report/diagnostics"
fixture="$root/rolling-slab-lanes-20261214"
mkdir -p target
work=$(mktemp -d "$PWD/target/cycle-timers.XXXXXX")
harness="$work/harness"
mkdir "$harness" "$work/results" "$work/src" "$work/site"
cp "$fixture/"{measure,summarize,recovery}.py "$harness/"
patch -s -d "$harness" -p1 < "$root/rolling-mean-buffers-20261214/dispatch.patch"
patch -s -d "$harness" -p1 < "$root/rolling-order-proof-20261214/lag-checks/residency.patch"
patch -s -d "$harness" -p1 < "$root/rolling-finite-mean-20261215/dense-input/stages.patch"
patch -s -d "$harness" -p1 < "$report/harness.patch"
cp "$report/phases.py" "$harness/"
patch -s -d "$harness" -p1 < "$diag/harness.patch"
export PYTHONPATH="$harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4 JAX_PLATFORMS=cpu
```

```bash
python3 -P "$harness/summarize.py" "$diag/samples.csv" | diff -u "$diag/summary.csv" -
python3 -P "$harness/phases.py" "$diag/samples.csv" | diff -u "$diag/phases.csv" -
```

## 临时扩展

仅在独立归档中应用探针。它要求每次路由都匹配指定的周期输入，没有通用输入的回退逻辑。工作区源码和产品构建不读取 ROLLING_CHECK。

```bash
git archive 09994d606debde81621b62690fd1856ec563edd6 | tar -x -C "$work/src"
patch -s -d "$work/src" -p1 < "$diag/probe.patch"
export CARGO_TARGET_DIR="$work/build" CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
(
    cd "$work/src"
    cargo build --release --locked -p calc-flow-python -p calc-flow --features calc-flow/benchmark-internals --lib
    cp -r python/calc_flow "$work/site/"
    cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$work/site/calc_flow/_native.so"
    sha256sum "$work/site/calc_flow/_native.so"
)
```

## 计时

四个逻辑 CPU 分属四个物理核。先确认本机拓扑可用。实际预检要求连续五次没有并发编译，间隔四秒。下面的命令遇到编译直接停止。普通双线程与四线程使用相同的四核掩码。受限双线程由脚本约束在 20、22。

```bash
SECONDS=0
lscpu -e=CPU,CORE
for i in 1 2 3 4 5; do
    if ps -C cargo -C rustc -C clippy-driver -C rust-lld -C cc1 -C cc1plus -C cmake -C ninja -C gmake -o comm=; then
        exit 1
    fi
    if [ "$i" -lt 5 ]; then sleep 4; fi
done
remaining=$((600 - SECONDS))
test "$remaining" -gt 0
export BASE_SITE="$(realpath "$work/site")" CANDIDATE_SITE="$(realpath "$work/site")"
export ROLLING_OUT="$work/results"
timeout --kill-after=10s "${remaining}s" taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
python3 -P "$harness/summarize.py" "$ROLLING_OUT/samples.csv"
python3 -P "$harness/phases.py" "$ROLLING_OUT/samples.csv"
```

原校验器接受缺少排序计时且路由计时为零的样本。补充检查后，[上一轮样本](../samples.csv)会触发 missing routing or ordering observations。两侧都校验实际加载路径、进程设置、CPU 预算、数值、行数、派发和有序交付。每轮每侧一个新进程。pair 0 为预热，十对正式数据交替 AB 和 BA，第二轮反序。负载日志依次记录本地时间、检测到的编译进程数和 CPU 压力。
