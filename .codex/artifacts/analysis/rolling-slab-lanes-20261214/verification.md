# 验证记录

## 实现前

主干 dbb4a857ecfcd23c8bf8cc91a8ec3bb81db4bafb，release 原生模块，固定 CPU 20、22、24、26，TOKIO_WORKER_THREADS=2。通过 #901 的 EngineCase 包装运行一次 100 万行 sma20，仅断言分派，不计时。输出通过 oracle，以下断言按预期失败。

```text
assert (numeric_lanes_started, numeric_parallel_rows) == (2, 999936)
actual (0, 0)
AssertionError
```

## 正确性检查

新增单元测试覆盖冷启动、恢复后再次执行、冻结页写时复制、提交前的回滚重试、空值、NaN、非字节对齐的位图合并、最后一个周期不完整、作业级互斥、额度不足、回调被丢弃和关闭检查点。运行器测试把 262,144 行拆成多个输入批，等水位线推进后核对原始列、每行均值、两个任务及 262,080 行并行更新。

第一次串并行状态比较仅在一侧执行解码，发现物理环形缓冲区头指针不同。解码按时间顺序重建缓冲区，两侧已统一恢复边界。测试保留了所有有效结果的逐位比较、内部状态比较和序列化比较。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  operator::rolling::kernel::slab:: operator::rolling::kernel::entity_parallel_tests:: \
  operator::rolling::ordered_stream:: operator::rolling::tests::ordered_sma20 \
  operator::rolling::tests::execution_diagnostics:: state::table::page_tests:: \
  runtime::streaming::runner::entity_work_tests::checkpointed_ \
  runtime::streaming::runner::entity_work_tests::managed_native_dual_sma \
  runtime::streaming::morsel_pool::tests::
```

第一次运行真实作业夹具时，测试输入的游标采用小端字节序，按字节比较时发生倒退。现使用大端编码。冻结测试在比较事务回滚和重新提交后结束冻结，再读取快照，遵守已有状态表快照约束。

## 复现测量

使用相同的 Python 环境，分别在两个提交的独立检出目录执行下列构建。设置 SITE 指向各自的空目录。所有扩展模块只放在构建产物目录。

```bash
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
cargo build --locked --release -p calc-flow-python -p calc-flow \
  --features calc-flow/benchmark-internals --lib
mkdir -p "$SITE"
cp -r python/calc_flow "$SITE/"
cp "${CARGO_TARGET_DIR:-target}/release/libcalc_flow_python.so" "$SITE/calc_flow/_native.so"
```

在候选检出目录设置 BASE_SITE 和 CANDIDATE_SITE 指向上一步生成的两个目录。测量脚本固定了本机 CPU 编号。复用相同编号前先核对物理核拓扑。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu
export REPORT="$PWD/.codex/artifacts/analysis/rolling-slab-lanes-20261214"
export ROLLING_OUT="$PWD/target/rolling-measurement"
export PYTHONPATH="$PWD:$REPORT${PYTHONPATH:+:$PYTHONPATH}"
mkdir "$ROLLING_OUT"
for site in "$BASE_SITE" "$CANDIDATE_SITE"; do
  TOKIO_WORKER_THREADS=2 PYTHONPATH="$site:$PYTHONPATH" \
    taskset -c 20,22 python3 -P "$REPORT/recovery.py"
  TOKIO_WORKER_THREADS=2 PYTHONPATH="$site:$PYTHONPATH" \
    taskset -c 20,22 python3 -P "$REPORT/fallback.py"
done
timeout --kill-after=10s 600s taskset -c 20,22,24,26 python3 -P "$REPORT/measure.py"
python3 -P "$REPORT/summarize.py" "$ROLLING_OUT/samples.csv" > "$ROLLING_OUT/summary.csv"
```

recovery.py 单独使用两段各 262,144 行的 SMA20，触发真实非终态检查点，再取消、恢复并验证全部输出。此项只验正确性，不参与吞吐统计。measure.py 和 summarize.py 沿用 [#901](https://github.com/wegamekinglc/calc-flow/pull/901) 的 EngineCase 配对方法，改用作业计数器核验正式实现。


fallback.py 只检查正确性。交替使用 64 个不同实体和单个热键占 63 行的周期，验证不规则输入的串行回退。对照还包括两个不同窗口均值之差，覆盖原有的通用实体并行路径。各使用 262,144 行，核对原始列、行序、每个有效位和每个浮点结果。价格使用可精确表示的二进制分数，可直接与按实体维护的 Python 队列逐行比较。

## 构建标识

基线构建耗时 166 秒，首版耗时 193 秒，最终版耗时 225 秒。主干与两个候选共用 Cargo.lock。以下为 SHA-256。

```text
Cargo.lock  00fd245596861588b357563ea3b0b9a3d470ca360de281b32235c5fcdcedadc7
dbb4a857    bb4526a11a65fdf82289e8e8c2db4005c9a98c469b68b05d7be074a2e3b1f7c7
089c07b6    059cc7f4ce189b03492b7212ab89a89b252168708ba70722786acea8a1e877df
bfa66e81    f9c1ebf0fc3a1221f720492bc958c4b7dc5777fedb7b9368c1978afc5b54d179
```

## 本地检查

在首版运行上述 Rust 选择集，通过 131 项，修正两处测试夹具后单独复验另外 2 项通过。最终版复验单窗口直接影响的 33 项，全部通过，包括 slab 模块、StateTable 页测试、真实运行器分派与有序 SMA20 分配测试。以下 Python 选择在两个候选上各通过 5 项，使用候选的 release 扩展。

```bash
TOKIO_WORKER_THREADS=2 PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" \
  python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch
```

cargo fmt、生产库 Clippy、测试配置 Clippy、报告脚本的 Ruff 检查与格式验证通过。测试配置 Clippy 覆盖修正后的测试夹具，生产库 Clippy 覆盖最终单窗口优化。没有改动项目 JSON Schema。仓库完整测试和覆盖率交由 GitHub CI。
