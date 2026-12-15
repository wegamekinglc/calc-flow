# 复现双批次工作线程实验

[预注册计划](plan.md)固定基线、样本数和判据。使用 Linux x86-64、Intel Core i9-13900HX、Rust 1.95.0、CPython 3.13.18。为两个独立进程提供同一原生文件。补丁只用于独立归档中的实验构建，常规编译无探针或绑核逻辑。CPU 20、22、24、26 对应本机物理核 10、11、12、13，两个受限 CPU 为 20、22。使用已安装本仓库 benchmark 依赖的解释器。

## 构建

从包含本报告的仓库根目录开始，在独立目录中应用 [Linux 补丁](probe.patch)。需先确认工作线程继承的 CPU 集合与可用并行度一致，并且系统允许线程缩小自己的 CPU 集合。无需更改宿主机 CPU 设置。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/mean-worker-placement-20261215"
mkdir -p target
scratch=$(mktemp -d "$PWD/target/mean-workers.XXXXXX")
mkdir "$scratch"/{src,site,harness,results}
```

仅复算时保留上述目录准备步骤，从下一节继续。重新测量时先完成编译。

```bash
git archive 6c08e9303137f84668367762ddbb86e732074282 | tar -x -C "$scratch/src"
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
    sha256sum "$scratch/site/calc_flow/_native.so"
)
```

## 复用现有基准

在同一个 shell 中执行。基于[原脚本](../rolling-slab-lanes-20261214/measure.py)，按[分阶段方案](../rolling-finite-mean-20261215/dense-input/verification.md#复算与测量)应用三个已有补丁，再应用[本次修改](harness.patch)。只复算已提交的统计时，跳过构建和启动原生作业。

```bash
harness="$scratch/harness"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -s -d "$harness" -p1 < "$root/rolling-mean-buffers-20261214/dispatch.patch"
patch -s -d "$harness" -p1 < "$root/rolling-order-proof-20261214/lag-checks/residency.patch"
patch -s -d "$harness" -p1 < "$root/rolling-finite-mean-20261215/dense-input/stages.patch"
patch -s -d "$harness" -p1 < "$report/harness.patch"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu
```

## 运行与复算

预留总计 600 秒，包括检查运行环境、启动、夹具、预热、校验和清理。执行前检查核心拓扑和其他编译任务，避免同机负载竞争。预检和测量都要从同一预算扣除。以下片段在发现其他编译活动时直接退出。

```bash
SECONDS=0
lscpu -e=CPU,CORE
for i in 1 2 3 4 5
do
    if ps -C cargo -C rustc -C cc1plus -C cc1 -C clang -C rust-lld -C cmake -C ninja -C gmake -o comm=; then
        echo 'Concurrent build detected' >&2
        exit 1
    fi
    if [ "$i" -lt 5 ]; then sleep 4; fi
done
remaining=$((600 - SECONDS))
test "$remaining" -gt 0
export BASE_SITE="$scratch/site" CANDIDATE_SITE="$scratch/site" ROLLING_OUT="$scratch/results"
timeout --kill-after=10s "${remaining}s" \
  taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
python3 -P "$harness/summarize.py" "$ROLLING_OUT/samples.csv"
```

以下两条命令使用已提交数据，不启动原生作业。

```bash
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
python3 -P "$report/analyze.py" | diff -u "$report/phases.csv" -
```

## 计时与观测

编译耗时 4 分 44 秒。加载的扩展 SHA-256 为 `77422434699ed4fe3693e3c19a15e740da2ce80deec1ad446fb2e7b040d8a943`。旧扩展缺少探针入口，同一空记录测试在本次构建上通过。补丁在新归档中应用后已比对源码及基准脚本。合成任务记录覆盖连续两批、相同线程复用、事件缺失、重复、绑核偏移和任务结束越界。

使用 [EngineCase](../../../../benchmarks/engine_comparison.py) 对每个样本从空状态启动一个普通托管作业。输入在计时前合并 Arrow 分块，断言每批 Data 只有一个完整 RecordBatch。输入就绪后采用基准的 [_measure_ready_clock](../../../../benchmarks/engine_stream.py) 计时，发送一批数据和水位，等待接收端交付这一批，再发送第二批数据和水位，最后拼成完整的表。首批包括等待首批输出，次批包括拼表。建池开销发生在第一批均线派发中。编译计划、作业启动到源就绪、输出校验、EOF 和作业结束均在主计时区间之外。计时中保留进程 CPU 预算检查。双批输入均使用同一个连续序列的参考结果，跨批保留 20 行窗口历史。

[分析脚本](analyze.py) 读取原始 trace 列。每个事件依次记录名称、编号、单调时钟纳秒、线程标识和采样瞬间的逻辑 CPU。pool 记录建池前的容量，spawned 表示创建线程的调用已全部返回。entry 和 ready 按池内工作线程索引配对，表示线程进入及完成 CPU 集合校验的时刻。B 在二者之间设置当前工作线程亲和性，A 也读取和校验继承的集合。任务按票号匹配 queued、start、end，起止线程必须相同。探针在读取时钟后加锁写入预留数组，入队探针位于队列锁内。两侧都带有记录、校验和系统调用开销。

按每次输出的起止时间定位两组 dispatch、resumed、installed 标记。在每组 dispatch 至 resumed 区间内检查均线任务的提交数和全部回调结束时间。以首批输入就绪到首批交付为 first，以首批交付到总体结束为 next。每批的 max_wait 是该批各任务从入队到回调开始的最长时间，包含锁和调度开销。overlap 为所有回调开始时刻上满足 start ≤ t < end 的最大数量。start_cpus 只统计回调起点，无法追踪中途迁移。install 从算子恢复到结果安装，包括结果读取、值合并、有效位及状态安装。调度与安装时间都已计入端到端结果。

比较各列时按 case、threads、round、pair、arm 关联两份详细 CSV。排除 pair 为零的预热后，每组每侧 20 条。各列独立取中位数，p95 使用 scripts.benchmark_suite.report.linear_percentile。分批变化按每轮 pair 对齐两侧 first_ns 或 next_ns 后调用同一模块的 paired_round 和 _paired_verdict，算法与两批总耗时一致。

[负载记录](load.csv)每行依次为上海本地时间、识别到的编译相关进程数和 /proc/pressure/cpu 的 some 行。运行中每两秒采样，无法排除短暂的竞争。排查提交线程与工作线程是否使用同一个 CPU 时，筛选 next_threads 小于 threads 的并行样本。next_submit_cpus 为入队时 CPU 的去重数，next_shared_cpus 为入队和回调开始两组 CPU 的交集大小，next_last_reused 为最后启动的回调所在工作线程在该批是否已有结束记录。
