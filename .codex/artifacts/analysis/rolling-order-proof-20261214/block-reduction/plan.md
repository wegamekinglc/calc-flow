# 固定块比较的代码生成修正

前一版 9a1bf4c2 的排序证明和数据回调开销有改善，整条路径五组都未确认提速。[前一轮样本](../lag-checks/samples.csv)单独保留。检查该 release 扩展发现，utf8_offset_lag_matches 在每个 32 元素块中展开了 32 次 Wrapped::call_mut。每次调用都要检查下标再执行一次差值计算。可用以下命令复核该二进制上的现象。重新构建时地址会变化。

```bash
nm -C "$LIB" | grep 'kernel::utf8_offset_lag_matches'
objdump -Cd --start-address=0x51296f0 --stop-address=0x5129a05 "$LIB" | grep -c 'call.*Wrapped.*call_mut'
objdump -Cd --start-address=0x3499d70 --stop-address=0x3499d84 "$LIB"
```

新候选直接累积差值与期望值的不同位，保持每个偏移、末端偏移及余数校验不变。需复核 release 汇编已消除上述逐元素调用，并用相同代码生成参数重建扩展。构建预计 4 分钟，单独计时。

主干仍为 38e21e136c7a4a1d85d4fa34da6b292fa964bea2。沿用[固定测量计划](../lag-checks/plan.md)，两版使用同一份计时和内存采集脚本。100 万行 SMA20 的 1T、2T、4T 分别覆盖串行和两种并行度，2T limited 检查限双核表现，1 万行 4T 检查小批量回退。各两轮，每轮 10 对，交替 AB 和 BA，第二轮反向，每进程预热一次。限时 600 秒，含夹具、启动、预热、校验和退出。不补样，不跨修订合并样本。端到端采用仓库的配对判定。数据回调、内存、CPU 和 p95 分列。
