# 并行均线工作线程的逐行开销

[初版](../README.md)的端到端结果存在较大波动。Codacy 报告了 try_mean_pair 和数值对照测试的复杂度问题。检查 13c6b19f 的 release 扩展发现，工作线程在无空值的均线输入上仍逐行调用 Array::is_null、NumericAccumulator::rows_cadence 和 DispersionFamily::loses_dispersion。以下命令适用于前一版的测量二进制。

```bash
nm -SC "$LIB" | grep 'OrderedMorsel .*::MeanLane>::run'
objdump -Cd --start-address=0x4601890 --stop-address=0x4602762 "$LIB" | grep -E 'call.*(is_null|rows_cadence|loses_dispersion)'
```

新候选按输入有效性选择读取方式，保留 NaN 策略和偏移切片的语义。把均线的有限值条件与补偿和的提交分开，避免为均值重复执行离散度检查。到期重建、计数溢出及异常输入仍走通用更新。工作线程的取消检查和出错位置保持原来的逐行顺序。

## 固定测量范围

以合并 #904 的 c77ce7c24bc9972e4dee80c44cd770d6da20f92c 为基线，复用[已核对主干源码的扩展](../verification.md)。候选为 codex/rolling-finite-mean 分支修正上述逐行开销后的实现。构建预计 5 分钟，单独计时。

沿用[前次计划](../plan.md)和相同分派校验。100 万行 SMA20 的 2T、4T 测两种实际并行度，2T limited 测限用两个物理核的表现。100 万行 1T 和 1 万行 4T 检查前一版有波动的串行对照。使用相同的四个物理核和限双核子集。两轮各 10 对，交替 AB 与 BA，第二轮反向。每个进程预热一次，共 200 次正式观测和 20 次预热，600 秒包含启动、夹具、预热、正确性校验与退出。不补样，不与初版合并统计。

就绪至完整 Arrow 输出的时间为主要指标。使用仓库 paired_round 和 _paired_verdict，两轮配对区间上界均低于 -5% 确认提升，两轮下界均高于 +5% 确认回退。另列 p95、进程 CPU、峰值 RSS 和分派。在计时外读取两侧已有的水位线阶段计数器，分别统计数值更新、Arrow 输出、实体解析与发送等待。数值更新包括派发、执行和等待工作线程完成的时间，无法单独推导线程空等时间。正确性单独验证恢复、热键回退和双均线。

## 实现前验证

在 a83608e0 运行两个定向测试。带空值的非零偏移切片在两种 NaN 策略下都通过。无空值切片的均值和 46 次通用更新均符合预期，但首个时间点之后仍对 510 行调用通用输入函数，预期为 0。finite_mean_lanes_skip_generic_updates_between_rebuilds 在此处按预期失败。
