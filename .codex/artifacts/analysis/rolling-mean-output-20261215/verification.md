# 定向验证与复现

基线为 219b6a626019454a947833b2179f5188320727b5，使用该提交的源码归档构建。候选为 30985ae595a2cc5c4b43421d57070e29a93470a1。两侧使用同一份 Cargo.lock 和相同配置。原生模块均放在 target 目录下。

## 正确性

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  state::table::core::mean::tests:: operator::rolling::kernel::slab::mean::output::tests:: \
  operator::rolling::kernel::slab::tests::mean_lanes:: operator::rolling::ordered_stream:: \
  checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary
cargo clippy --locked --offline -p calc-flow --lib --profile test \
  --features benchmark-internals -- -D warnings
```

按[构建与恢复步骤](../rolling-slab-lanes-20261214/verification.md#复现测量)在两个检出目录分别构建并执行 recovery.py 和 fallback.py。对候选运行[六项 Python 测试](../rolling-order-proof-20261214/verification.md#定向验证)。恢复和回退比较使用同样的输入、CPU 亲和性、Tokio 工作线程数和参考结果。

## 测量脚本

复用[上一阶段的脚本与命令](../rolling-finite-mean-20261215/dense-input/verification.md#复算与测量)。三份补丁的路径不变。应用完补丁后将 report 设置为本目录，即可用 summarize.py 和原始样本重算端到端统计及四项分阶段中位数。复测时使用本阶段两侧的安装目录。

各轮区间由 scripts.benchmark_suite.report 中的 paired_round 计算。每个工作负载按 round 和 pair 匹配两侧，排除 pair 为 0 的预热，保留其他全部观测。用 wm_us 复算水位线时间，用 arrow_ns 除以 1000 得到 Arrow 输出的微秒数，用 numeric_ns 除以 1000 得到数值阶段的微秒数。

## 修正与测试范围

初版的页表分配测试仍调用原来的工作线程方法，编译发现该调用已失效。测试已移至输出模块，在原有 4 个键之外增加 16 个键的直接写入路径。两种布局都在测试线程中直接执行两路 evaluate_into，测量它们及写入回调的合计分配，沿用低于 4,096 字节的断言。该项测试不含线程池启动和调度。

在 7828ab9c 上，前述 23 项 Rust 测试全部通过。Clippy 还发现一个多余的分号，以及基线中私有 late_output 诊断数组构造函数的冗余 Result。8b30fc86 单独移除该包装，两处调用改为直接取值。30985ae5 去掉均线工作线程中的多余分号。定向复验命令如下。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  operator::late_output::tests:: aligned_mean_lanes_write_in_output_order_without_copying_values
```

在 30985ae5 上，8 项迟到数据测试和 1 项并行输出复验均通过。Clippy 和格式检查通过。最终 release 构建通过 6 项 Python 测试。[取消与恢复](recovery.json)、[热键和双均线](fallback.json)的 JSON 与基线逐字节一致。

## 构建信息

使用 Linux x86-64、Intel Core i9-13900HX、Rust 1.95.0、CPython 3.13.18。基线和最终候选的 Cargo release 构建分别耗时 187 秒、220 秒。中间版本的构建未用于测量。两侧采用独立的原生库副本，SHA-256 如下。

```text
219b6a62    559a7b2bc79abc662d16e11e441914fc333248ec6f12c72a835bbd8fa44000e0
30985ae5    4fcc27fbc04191a0d29be49c56be2d0f01eb0f1b42df87ccdab8cd77f4749b49
```

汇编核对使用下列命令。重新编译后需按符号表调整地址。

```bash
nm -SC "$LIB" | grep 'mean::MeanTask as .*OrderedMorsel>::run'
objdump -Cd --start-address=0x42d2380 --stop-address=0x42d304f "$LIB" | grep -C 8 42d29f9
```
