# 队列与内存实验复现

## 版本和边界

主干 8e3876bbd21600c0302ff7757b6c598bcfa47cb5，Intel Core i9-13900HX，Linux x86-64，CPython 3.13.18，Rust 1.95.0，系统 glibc 2.43，libjemalloc2 5.3.0-4。每组两个独立进程运行同一个原生文件。两个版本用独立目标目录同时编译，复用已有依赖，构建耗时不计入测量预算。

| File          | Seconds | SHA-256                                                          |
|---------------|---------|------------------------------------------------------------------|
| Ordinary      | 202     | d74372e26998e5a50de8d8c79eecde25c0f6b3a62378203a2833c828086d4ee3 |
| Instrumented  | 210     | a1340334826b3dcb799a66dd8156acf153ead42509627b4b279de9007a9ed691 |
| jemalloc      | system  | 88abf640d394354438475ed5978616475fb28d95390f347ecfcee6ddf3beffc8 |

2026 年 12 月 15 日上海时间 23 时 50 分 28 秒开始预检，23 时 50 分 45 秒启动无探针测量，23 时 51 分 40 秒完成。含预检、链接检查、夹具、预热、校验、退出及统计共 72 秒。无探针与诊断脚本分别为 31.81 秒和 21.79 秒。启动前隔四秒检查五次，计时中每两秒检查。27 条[负载记录](load.csv)均未见编译进程，宿主机仍可能有其他短时活动。

## 准备

从含报告的仓库根目录运行。需要原基准依赖和 Python 环境。只复算时执行准备和离线校验两段即可。脚本补丁基于主干已有的三个基准补丁。已在干净归档逐文件比较重放结果。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/mean-queue-pages-20261215"
mkdir -p target
work=$(mktemp -d "$PWD/target/queue.XXXXXX")
harness="$work/harness"
mkdir "$harness" "$work/run" "$work/diagnostic"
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
QUEUE_TRACE=0 python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
QUEUE_TRACE=1 python3 -P "$harness/summarize.py" "$report/traces.csv" | diff -u "$report/trace_summary.csv" -
python3 -P "$report/queue_trace.py" "$report/traces.csv" | diff -u "$report/batches.csv" -
```

原始文件含预热 pair 0，计算汇总时剔除预热。按配置、轮次和 pair 逐一匹配 A、B，保留慢值。每次固定确认两次交付、1,048,576 行和 1,048,448 行并行工作。每批的首个周期在算子内执行。通过行序摘要核对 Arrow schema、有效位和非空值，另有全量数值基准。阶段表将对应的纳秒数换为秒后调用同一个 summarize.aggregate，诊断时间先按每条样本合计两批。其他分批表按记录分组直接取中位数或计数。

旧数据没有等待事件，原配对脚本也会接受缺少分配器字段的记录。新增检查后均会拒绝。还用副本分别删去线程入口、等待、返回和全部等待与返回事件，四种均拒绝。增加 last_return_ns 后复算，176 条记录原有的 35 个字段逐一一致。

## 构建

[探针](probe.patch)只在临时归档使用，单进程同一时间只允许一个被测作业。记录器有固定的 256 条事件上限。该补丁不进入普通构建。构建路径和依赖缓存可能影响复现构建的文件摘要。

```bash
export CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
for version in site probe; do
    src="$work/$version-src"
    mkdir "$src" "$work/$version"
    git archive 8e3876bbd21600c0302ff7757b6c598bcfa47cb5 | tar -x -C "$src"
    if [ "$version" = probe ]; then patch -s -d "$src" -p1 < "$report/probe.patch"; fi
    (
        cd "$src"
        export CARGO_TARGET_DIR="$work/$version-target"
        cargo build --release --locked -p calc-flow-python -p calc-flow --features calc-flow/benchmark-internals --lib
        cp -r python/calc_flow "$work/$version/"
        cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$work/$version/calc_flow/_native.so"
        sha256sum "$work/$version/calc_flow/_native.so"
    )
done
```

## 两组分配入口与计时

预检时直接从解释器查询 malloc 的地址，两侧都指向 Python 可执行文件。为区分实际绑定，在另起的导入进程对两个版本分别检查分配入口，见[分配器链接记录](bindings.txt)。记录保留 malloc 和 free 指向解释器的条目，同时验证其他绑定中 malloc、free、calloc、realloc 和 posix_memalign 均出现目标库。测量进程关闭链接调试，在创建夹具之前检查 LD_PRELOAD、进程映射、扩展路径和 CPU 掩码。该方法不识别各依赖内部私有分配器。

命令中的系统库位置和 CPU 编号针对原机。先用 lscpu 检查物理核。启动时无预加载、链接调试或额外的分配器调优配置。诊断父进程限制在 CPU 16，测量子进程在 CPU 20、22、24、26，限双核组只用 20、22。测量子进程自行设置 B 侧预加载。原机在计时期间继续检查编译干扰。下面的复现步骤使用相同时间上限，预检不通过即停止。

```bash
SECONDS=0
export JEMALLOC=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
sha256sum "$JEMALLOC"
lscpu -e=CPU,CORE
for i in 1 2 3 4 5; do
    if ps -C cargo -C rustc -C clippy-driver -C rust-lld -C cc1 -C cc1plus -C cmake -C ninja -C gmake -o comm=; then exit 1; fi
    if [ "$i" -lt 5 ]; then sleep 4; fi
done
for version in site probe; do
    for arm in base candidate; do
        lib=''
        expected=libc.so.6
        if [ "$arm" = candidate ]; then lib="$JEMALLOC"; expected=libjemalloc.so.2; fi
        log="$work/$version-$arm.bindings"
        LD_DEBUG=bindings LD_PRELOAD="$lib" PYTHONPATH="$work/$version:$PYTHONPATH" \
            python3 -P -c 'import calc_flow._native' 2>&1 | grep '/calc_flow/_native.so ' > "$log"
        for symbol in malloc free calloc realloc posix_memalign; do
            grep -F "/$expected [" "$log" | grep -F "symbol \`$symbol'" >/dev/null
        done
    done
done
export BASE_SITE="$work/site" CANDIDATE_SITE="$work/site" QUEUE_TRACE=0 ROLLING_OUT="$work/run"
test "$SECONDS" -lt 600
timeout --kill-after=10s "$((600-SECONDS))s" taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
export BASE_SITE="$work/probe" CANDIDATE_SITE="$work/probe" QUEUE_TRACE=1 ROLLING_OUT="$work/diagnostic"
test "$SECONDS" -lt 600
timeout --kill-after=10s "$((600-SECONDS))s" taskset -c 16 python3 -P "$harness/measure.py"
```

## 事件含义

- 线程进入工作函数后标记 online。队列加锁后，调用条件变量等待前标记 waiting，返回并重新获得锁后标记 awake。队列内事件使用同一把互斥锁。online 与队列事件通过事件记录器的写入顺序关联。时间戳对照按每次正式首批第一项与最后一项入队时刻，分别统计 online 的墙钟纳秒值小于等于该时刻的线程数。将这两个计数和 online_first、online_last 逐项比较。
- 首个与最后一个入队时分别取已记录的工作线程和等待线程集合。末项出队时若某个线程仍处于首项入队前的同一等待区间，计入 pending_at_drain。last_return_ns 是这些等待区间最晚返回时刻减末项出队时刻，无符合条件的线程时留空。两路任务在四线程池中无需全部线程，此列主要用于四路。
- 按任务号关联入队、出队和回调，使用 CLOCK_MONOTONIC。最后结束的回调定义关键任务。线程 CPU 和轻微缺页使用同线程的 CLOCK_THREAD_CPUTIME_ID 和 getrusage 之差。不得跨线程相减。任务结束后的清理票据不计入数值任务。
- 父进程从子进程的 /proc 状态取 RssAnon，选取合并开始前与结束后各 0.5 毫秒内的最近完整读取。缺失留空，不插值。快照可能含结果安装、释放和进程内其他活动。所有批次都参与耗时和缺页统计。
