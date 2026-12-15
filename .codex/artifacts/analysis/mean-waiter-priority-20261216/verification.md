# 验证与复现

从含报告的仓库根目录运行，使用安装了仓库基准依赖的 Python 环境。仅复算时执行准备脚本和离线校验即可。实际构建和测量环境为 Linux x86-64，Intel Core i9-13900HX，CPython 3.13.18，Rust 1.95.0。使用系统分配器。

## 准备脚本

还原主干已有的三个测量补丁后，应用[本轮补丁](harness.patch)。测量进程校验两侧独立目录、加载的扩展路径和探针模式。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/mean-waiter-priority-20261216"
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
python3 -P "$report/queue_trace.py" "$report/traces.csv" | diff -u "$report/batches.csv" -
```

统计时剔除预热 pair 0，按配置、轮次和 pair 配对，保留所有正式慢样本。各阶段把每条记录对应的纳秒数换算成秒，按原来的分组和顺序传给 summarize.aggregate。带探针的阶段统计先合计同一样本的两批。分批结果单独统计。

## 构建

[实验补丁](priority.patch)只应用于 B，同时包含调度实现和测试。仅在两个诊断归档中使用[共用探针](probe.patch)及对应的队列记录补丁（[A](base-trace.patch) 或 [B](candidate-trace.patch)）。单进程同一时刻只运行一个被测作业，探针最多保存 256 条事件。普通构建不含探针。

```bash
export CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
for variant in base candidate base-probe candidate-probe; do
    src="$work/$variant-src"
    mkdir "$src" "$work/$variant"
    git archive 8e3876bbd21600c0302ff7757b6c598bcfa47cb5 | tar -x -C "$src"
    arm="${variant%-probe}"
    if [ "$arm" = candidate ]; then
        patch -s -F0 -d "$src" -p1 < "$report/priority.patch"
    fi
    if [ "$arm" != "$variant" ]; then
        patch -s -F0 -d "$src" -p1 < "$report/probe.patch"
        patch -s -F0 -d "$src" -p1 < "$report/$arm-trace.patch"
    fi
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
export BASE_SITE="$work/base" CANDIDATE_SITE="$work/candidate" ROLLING_OUT="$work/plain" HISTORY_TRACE=0
test "$SECONDS" -lt 600
timeout --kill-after=10s "$((600-SECONDS))s" taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
export BASE_SITE="$work/base-probe" CANDIDATE_SITE="$work/candidate-probe" ROLLING_OUT="$work/traced" HISTORY_TRACE=1
test "$SECONDS" -lt 600
timeout --kill-after=10s "$((600-SECONDS))s" taskset -c 16 python3 -P "$harness/measure.py"
```

## 调度行为

先在原队列上增加等待计数字段和测试注入点，保持取队行为。首次编译发现夹具从 Vec 下标移动了拥有所有权的票据，改为消费迭代器。两个测试随后按预期失败，分别是 `assertion failed: yielded` 和 `assertion failed: job.is_none()`。前者要求调用一次让出操作并在无人接手时仍能取得队首，后者在让出期间取消整个池，要求重新检查取消和退还配额。这些断言描述新的调度行为，原队列没有开放这个让出时机。

测试夹具在已停止工作线程的实例上设置等待数，精确控制重新加锁前发生的动作。另检查首次取队、无等待线程、两线程池和队列长度超过等待数时不会让出。实际线程的唤醒、取消、错误和资源回收由原有计算池用例覆盖。[31 个定向测试](tests.txt)全部通过，Clippy 和格式检查通过。以下命令仅在构建步骤还原的普通候选目录执行。

```bash
(
    cd "$work/candidate-src"
    export CARGO_TARGET_DIR="$work/candidate-target"
    cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
        runtime::streaming::morsel_pool:: kernel::slab::tests::mean_lanes:: \
        native_rolling_checkpoint_restores_pending_rows_at_the_next_watermark \
        checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary
    cargo clippy --locked --offline -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
    rustfmt --edition 2024 --check --config skip_children=true crates/calc-flow/src/runtime/streaming/morsel_pool/{mod,tests}.rs
)
```

## 独立正确性检查

以下只验证正确性。2T 每批 262,144 行，4T 每批 524,288 行，满足每路至少 131,072 行的派发条件。两个版本分别核对持久化后的取消、恢复、结果摘要、数值误差与并行派发。另在限双核下检查倾斜键的单均线和双均线。

```bash
sed 's/524_288/1_048_576/g;s/262_144/524_288/g' "$harness/recovery.py" > "$harness/recovery4.py"
export ROLLING_OUT="$work"
for build in base candidate; do
    (
        export PYTHONPATH="$work/$build:$PYTHONPATH"
        TOKIO_WORKER_THREADS=4 taskset -c 20,22,24,26 python3 -P "$harness/recovery4.py"
        export TOKIO_WORKER_THREADS=2
        taskset -c 20,22 python3 -P "$harness/recovery.py"
        taskset -c 20,22 python3 -P "$root/rolling-slab-lanes-20261214/fallback.py"
    )
done
```

## 诊断口径

- 按票据号关联入队、出队、数值回调开始和结束，分开处理首批与第二批。最后结束的回调为关键任务。用 CLOCK_MONOTONIC 记录墙钟，用同线程的 CLOCK_THREAD_CPUTIME_ID 和 getrusage 计算 CPU 与缺页增量。两批交付后的清理任务不计入数值统计。
- 在队列锁内，进入条件变量等待前记 waiting，返回并重新获得锁后记 awake。系统可能已经通知正在等待的线程。测量无法再分出等待内核调度和重新加锁各占多少。
- B 在准备让出 CPU、仍持有锁时记 offer，记录当时队首。按队首最终由哪个线程取走判断领取者。多名返回线程可能为同一票据分别让出。first_offer_ns 和 pickup_ns 取每批第一次让出的票据，从该票据入队到首次让出、首次让出到出队的墙钟时间。后者含解锁和调度，不能单独表示 yield_now 的执行耗时。
- 分析脚本校验队列顺序、等待区间、让出前的任务完成记录及等待人数。用三个合成序列核对原线程、原等待线程、其他线程三种情况，并检查未完成任务即让出的记录会被拒绝。回放上一轮的 176 批记录，原有 36 个字段逐项一致。
- 诊断父进程在合并前后各 0.5 毫秒内选择临近的完整匿名驻留量快照，缺失留空。采样和锁内打点均会扰动时序。普通组完全不使用这些探针。

## 构建记录

A 的两个文件从 [#970](https://github.com/wegamekinglc/calc-flow/pull/970) 复用，核对了 SHA-256。B 使用 b15985ee 中的补丁。全部补丁重新应用到干净归档并与构建源逐文件比对。构建用时含安装到独立目录并校验摘要。A 的用时为原构建记录。B 的两套构建与本地测试、静态检查以及同机其他编译并行，超过了预估的 3 至 6 分钟。这些工作全部单独计时。

| File          | Seconds | SHA-256                                                          |
|---------------|---------|------------------------------------------------------------------|
| A ordinary    | 202     | d74372e26998e5a50de8d8c79eecde25c0f6b3a62378203a2833c828086d4ee3 |
| A probe       | 210     | a1340334826b3dcb799a66dd8156acf153ead42509627b4b279de9007a9ed691 |
| B ordinary    | 524     | b65aff204989ad89d70fd49f9043216b9f012e5e8eea5d3c7b22e6b6963af2f4 |
| B probe       | 529     | 70ca0fdf6900e476d2e83c185ac42d44698ce36aea87083f4b6b8f4885530ff2 |

[基线 2T](base-recovery2.json) 与[候选 2T](candidate-recovery2.json)、[基线 4T](base-recovery4.json) 与[候选 4T](candidate-recovery4.json) 分别在 epoch 2 完成检查点，取消后从该检查点恢复。恢复前后每批各派发 262,080 行和 524,224 行。两侧的全量校验、摘要和工作量一致，另有相同的[回退检查结果](fallback.json)。

## 计时记录

2026 年 12 月 16 日上海时间 00 时 21 分 24 秒开始[预检](preflight.csv)。同机有其他编译进程，连续五次未发现编译后，于 00 时 22 分 49 秒启动普通组，00 时 23 分 45 秒完成诊断及统计。从预检到结束共 141 秒，普通和诊断脚本各用 32.44 秒和 21.15 秒。预检上限为 450 秒，外层超时 590 秒，另留 10 秒终止进程。计时期间每两秒检查一次，28 个[负载快照](load.csv)均未发现编译进程。该检查无法排除其他短时活动。

要复核按任务去重的结果，从 traces.csv 选 threads 为 4、arm 为 candidate 且 pair 大于零的行。在每行内按事件记录顺序处理，同一 key 只取首次 offer。对每个线程用 waiting 添加、awake 移除，在首次 offer 时保存该集合及让出的线程。匹配同一 key 的 dequeued 事件，按其线程分类。每行都是一次新作业，跨行不复用票据编号。定时样本中全部 offer 均落在数值任务内。按批次统计首次让出前后时长时，选 batches.csv 中 pair 大于零且 offers 大于零的行，分别取 first_offer_ns 和 pickup_ns 中位数。

第二批入队与出队间隔为事后分析。按每条正式记录第二个 dispatch 至第二个 resumed 之间的事件取值。分别计算最晚 queued、最晚 dequeued 相对最早 queued 的墙钟差，再分组取中位数。把各自时间戳与本批最早 end 对照，统计存在已完成回调的批数。
