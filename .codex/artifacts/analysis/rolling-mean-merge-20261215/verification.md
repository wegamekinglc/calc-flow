# 复现与定向验证

## 构建

主干 b9a734f3163a7b5f7c5d0f2c064524e38074e718 的归档与候选 0d1a947a803e89a6f6d44fa572ab4bfae38e9829 使用同一个 Cargo.lock、Rust 1.95.0 和 CPython 3.13.18，在 Linux x86-64 的 Intel Core i9-13900HX 上构建。按[构建及恢复脚本](../rolling-slab-lanes-20261214/verification.md#复现测量)分别构建两侧的原生扩展，开启 benchmark-internals，关闭 LTO，使用 16 个代码生成单元。

## 采样前的实现核对

初版 710a7b39 使用 zip、flat_map 和 flatten。72756916 增加了相同输出数组的指针检查。22 项 Rust 测试和 6 项 Python 测试通过。独立函数编译出的循环与完整 release 构建不同。检查初版原生库的汇编，双路每路 32 个值的循环在 0x44408c0 处开始，每次循环内出现 5 次通过 memcpy 指针的调用。这个版本未运行计时，也没有计入样本。最终版本 0d1a947a 对固定宽度预先初始化目标数组并直接复制到对应切片。初始化位于数值阶段，耗时纳入端到端比较。

主干的 interleave 内层循环在 0x4f94603 调用 Vec::reserve，在 0x4f9461f 调用 memcpy。容量检查不表示发生了重新分配。以下为本次构建的核对命令，复现时须根据符号表调整地址。

```bash
nm -SC "$LIB" | grep 'slab::mean::interleave'
objdump -Cd --start-address=0x4f944b0 --stop-address=0x4f94eee "$BASE_LIB"
objdump -Cd --start-address=0x4440880 --stop-address=0x44409ab "$INITIAL_LIB"
```

## 正确性

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  operator::rolling::kernel::slab::tests::mean_lanes:: \
  operator::rolling::kernel::slab::mean::tests:: \
  state::table::core::mean::tests:: operator::rolling::ordered_stream:: \
  checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary \
  mean_worker_uses_reserved operator::late_output::tests:: \
  operator::rolling::tests::late:: operator::cross_section::tests::late::
```

新增 mean_merge_batches_full_ticks 对照串行输出、提交后的状态、成功提交的并行任务数和按路追加的次数。输入包括空值和 NaN。另一个测试使用窗口大小为 1 的均线，对两路与四路分别检查每路 1、2、3、4、8、16、32、64 个键，确认输出顺序和值与输入相同，并确认 Arrow 值缓冲区的起始指针与预留数组一致。该测试直接调用合并逻辑，覆盖独立于调度门槛的形状。

在两个版本上运行 recovery.py 和 fallback.py，比较输出 JSON。对候选运行[六项 Python 测试](../rolling-order-proof-20261214/verification.md#定向验证)。

## 配对测量与重算

使用[已有脚本和三份测量补丁](../rolling-finite-mean-20261215/dense-input/verification.md#复算与测量)。应用完 stages.patch 后，将 report 改为本目录，重算本轮结果。复测时将 BASE_INSTALL 和 PR_INSTALL 设为两侧的独立安装目录。先核对 CPU 拓扑。脚本的普通组使用 CPU 20、22、24、26，限双核组仅使用 20 和 22。

```bash
report="$root/rolling-mean-merge-20261215"
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
```

按 case、threads 分组，跳过预热 pair=0。在每轮中按 pair 配对两侧数据，用 scripts.benchmark_suite.report.paired_round 计算配对变化率区间。分阶段同样处理，水位线用 wm_us，数值更新和 Arrow 输出分别用 numeric_ns 和 arrow_ns 除以 1000 折算成微秒。原始数据另含每次观测的进程 CPU、峰值 RSS、计时外采集的常驻内存、摘要及分派计数。

## 最终二进制与集成版本

候选在两路每路 32 个值时，从 0x466f460 到 0x466f4bb 的循环每次直接向输出复制两个 256 字节块。四路每路 16 个值时，从 0x466f820 到 0x466f9d1 使用向量搬移指令。两处均一次前进 512 字节，循环内部不再调用 Vec::reserve。其他宽度的汇编可能不同。

```bash
objdump -Cd --start-address=0x466f460 --stop-address=0x466f4bd "$PR_LIB"
objdump -Cd --start-address=0x466f820 --stop-address=0x466f9d7 "$PR_LIB"
```

Cargo release 构建耗时分别为 229 和 273 秒，初版构建另用 248 秒。两侧使用各自的新副本，原生模块 SHA-256 如下。

```text
b9a734f3    d71bb30d920aedd3357efda521d1e45979bd124a6cfe1c5fda693af5e970bb95
0d1a947a    86fe620eacf2012288c5556ca90c9d5641accbb3f882a20bcc45bda6800bb427
```

两侧定时版本均在 #954 之前，均未包含迟到数据处理变化。集成版本合入 707e1621 后，该提交的 late_output::record_chunk 触发 Clippy 的 manual_repeat_n。b1647f14 仅将常量字符串迭代器改用 repeat_n。合并前构造的集成测试目录与 b1647f14 的 crates/calc-flow/src 逐文件相同。性能版本和集成版本的均线实现、测试均相同。

```bash
cargo clippy --locked --offline -p calc-flow --lib --tests --profile test \
  --features benchmark-internals -- -D warnings
```

集成版本 50 项 Rust 测试和上述 Clippy 命令均通过，包含 28 项迟到数据测试。变更文件的 rustfmt 检查通过。最终计时版本的 6 项 Python 测试均通过，取消恢复、热键和双均线两侧结果文件逐字节一致。
