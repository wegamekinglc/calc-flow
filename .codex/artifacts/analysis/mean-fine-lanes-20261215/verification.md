# 周期均线任务细分的复现与验证

## 版本

Linux x86-64，Intel Core i9-13900HX，Rust 1.95.0，CPython 3.13.18。两侧同一份 Cargo.lock，使用相同 release 参数。计时扩展启用 benchmark-internals，不含 #963 的探针和 CPU 亲和性改动。原生文件身份如下。

| Build | Commit   | Build time | SHA-256                                                          |
|-------|----------|------------|------------------------------------------------------------------|
| Base  | 7c00ef44 | 195 s      | 120ebd284e42549cbbeb951bfc6346844c1e1fc79016503b289f5be8dd6acaae |
| Split | 16e88692 | 174 s      | 9e0368270d281b9b15527d5ab892e8967e75f0d05d64112f65b9c5cc633afcda |

从包含报告的仓库根目录运行，使用已安装 benchmark 依赖的 Python 环境。以下步骤将构建与两份测试安装放在 target 下。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
report="$root/mean-fine-lanes-20261215"
fixture="$root/rolling-slab-lanes-20261214"
mkdir -p target
work=$(mktemp -d "$PWD/target/fine-mean.XXXXXX")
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
build_mean_extension base 7c00ef44f0a43b4277c339abef711dffbb4606b6
build_mean_extension head 16e886928f2b637079a96dd865af691c0738feb0
```

## 串行对照与恢复

在完整周期均线测试中，使用 64 个键、空值、NaN 和普通数值检验连续两批。四工作线程派发八个任务，两个工作线程派发四个任务。若物理池大于原任务数，保持原任务数。四线程池只有原拆分所需的内存额度时仍应使用四份任务。逐批比较输出与提交后的状态，并验证排空后归还额度。

主干未细分任务时，[新增测试](plan.md#实现前失败)观察到四份任务，预期为八份。候选通过 21 项 Rust 定向测试。取消测试覆盖首次运行和已有状态，阻止工作线程进入首次更新，在四份任务中仍有排队任务时丢弃回调。检查原状态恢复、未排空时拒绝重入、排空后可以再次申请额度。

下方命令覆盖发生变动的单均线、底层状态、结果汇合和最终批次边界。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  kernel::slab::tests::mean_lanes:: state::table::core::mean::tests:: \
  operator::rolling::ordered_stream::tests:: mean_worker_uses_reserved \
  checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary
cargo clippy --locked --offline -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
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

候选通过 5 项 Python 测试。两侧的[非周期均线与双均线](fallback.json)输出摘要和调度记录逐字节一致。[恢复记录](recovery.json)包含取消前和恢复后的状态。检查每个版本从本次已提交的非终止 epoch 恢复，完整交付 1,048,576 行且有序摘要相同。每批核对并行行数 524,224，主干派发两份任务，候选派发四份。

```bash
TOKIO_WORKER_THREADS=2 PYTHONPATH="$work/head:$PYTHONPATH" python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch
for arm in base head; do
    ROLLING_OUT="$work" TOKIO_WORKER_THREADS=2 PYTHONPATH="$work/$arm:$PYTHONPATH" \
      taskset -c 20,22 python3 -P "$harness/recovery.py" > "$work/$arm-recovery.json"
    ROLLING_OUT="$work" TOKIO_WORKER_THREADS=2 PYTHONPATH="$work/$arm:$PYTHONPATH" \
      taskset -c 20,22 python3 -P "$fixture/fallback.py" > "$work/$arm-fallback.json"
done
diff -u "$work/base-fallback.json" "$work/head-fallback.json"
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

## 静态检查

修改的 Rust 文件通过 rustfmt，核心库通过上面的 Clippy 检查。复原的三个测量脚本和 phases.py 通过 Ruff 检查及格式校验。未在本机运行全仓回归和覆盖率。
