# 流式引擎优化汇总

## 已进入主干的工作和早期原型

下列数字来自各阶段当时的配对实验，使用的主干、输入和时钟并不相同。百分比不能相加。最终组合的取舍只看[本次实测](README.md)。

- [第一轮报告](../streaming-engine-results-20261213/README.md)覆盖 #873、#876 至 #881。包括 Join 分块交付、Rolling 布尔列、ASOF 淘汰、SQL 检查点、双表达式执行和窗口键复用。64,000 行布尔列 RSI20 耗时中位数下降 95.80%，千万行四线程分组下降 25.46%。
- [第二轮报告](../streaming-engine-wave2-20261213/README.md)覆盖 #883 至 #891、#895 至 #897 的输出转换、窗口、Join、投影、聚合、滚动执行和生命周期工作。八个分支集成时，千万行四线程投影、分组、Join、SMA20 分别下降 50.58%、53.63%、27.10%、9.88%。两轮原报告保留了 Polars、DataFusion 等开源引擎各自的适配条件和对照数据。
- [#901](https://github.com/wegamekinglc/calc-flow/pull/901)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/54b2c5197e3fd5dbbf9b5b51ef5005941296e8d7/.codex/artifacts/analysis/stream-scale-poc-20261214/README.md)）比较了 Join、Window 和 SMA20 多线程原型。Join 和 Window 没有确认收益。只有 Rolling 进入后续实现。
- [#902 并行均线](../rolling-slab-lanes-20261214/README.md)将百万行 SMA20 的 2T 耗时中位数由 27.991 降至 17.771 毫秒，4T 由 29.233 降至 13.800 毫秒。限双核 2T 下降 35.31%。
- [#903 按页撤销与缓冲预留](../rolling-mean-buffers-20261214/page-undo/README.md)在 2T 下降 17.11%。[#904 周期排序验证](../rolling-order-proof-20261214/block-reduction/README.md)和 [#905 有限值更新](../rolling-finite-mean-20261215/dense-input/README.md)在限双核 2T 分别下降 25.97% 和 20.57%。这些收益已包含在本轮基线。

## 本次合成一个版本的六项改动

1. [#966](https://github.com/wegamekinglc/calc-flow/pull/966)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/70888372c0d0513a2fb363199dc88fae428ada86/.codex/artifacts/analysis/rolling-cycle-proof-20261215/README.md)）复用同一不可变 Utf8 键数组的重复周期证明。输入不匹配时重新验证，保留首周期唯一性检查。恢复和重试不依赖已缓存的证明。
2. [#965](https://github.com/wegamekinglc/calc-flow/pull/965)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/f2d719fcf018613f67adae8e9755e5d2985233df/.codex/artifacts/analysis/mean-fine-lanes-20261215/README.md)）在行数、键数、线程池宽度和配额允许时，每个工作线程分配两份任务。没有增加线程。
3. [#964](https://github.com/wegamekinglc/calc-flow/pull/964)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/e65c0246a95c6c3595195c8b63f0aa9d7f14975a/.codex/artifacts/analysis/mean-group-wakeup-20261215/README.md)）在池宽和当前配额允许时，一次性为全组任务申请额度并按顺序入队。额度不足时保留逐项提交。
4. [#971](https://github.com/wegamekinglc/calc-flow/pull/971)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/98cab83d61eac5c7d8df40f566601e9315079097/.codex/artifacts/analysis/mean-waiter-priority-20261216/README.md)）在四线程池中，刚完成工作的线程遇到等待者足够接手剩余队列时，可以释放锁并让出一次 CPU。重新加锁后检查取消和队首。这个判断适用于共享计算池的所有工作种类。
5. [#968](https://github.com/wegamekinglc/calc-flow/pull/968)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/78e5596f8801edc00a34143108fc40ae845474d7/.codex/artifacts/analysis/mean-input-history-20261215/README.md)）第一窗之后从不可变输入批次读取移出窗口的值和重建历史。最后一窗写回原有环形布局。
6. [#958](https://github.com/wegamekinglc/calc-flow/pull/958)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/f477a592f99c2eb3c24a82c9af92f81ed686dafb/.codex/artifacts/analysis/rolling-mean-merge-20261215/README.md)）定宽切片按完整周期合并，非规则宽度继续逐片追加。保留私有结果、行序、有效位及事务边界。

组合时还统一了八份任务的成组准入和输出合并。增加了测试，验证工作线程让出期间另一方取走队首后重新领取下一项的行为。运行时行为见[托管周期均线](../../../../docs/table-engine/runtime-envelope.md#periodic-rolling-means)。独立分支上的无关修理没有重复带入。

## 互斥方案与诊断工具

- [#952](https://github.com/wegamekinglc/calc-flow/pull/952)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/ae03ff67a677063454e7f505a5f9325d278c4e91/.codex/artifacts/analysis/rolling-mean-output-20261215/README.md)）用共享存储直接写最终位置，与 #958 的私有缓冲合并互斥。四线程数值阶段由 3.731 增至 8.495 毫秒，确认回退。组合选择 #958。
- [#963](https://github.com/wegamekinglc/calc-flow/pull/963)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/c8b4f218b085aa57cedf407ecab484b148f33150/.codex/artifacts/analysis/mean-worker-placement-20261215/README.md)）的绑核试验改善过第二批排队，未证实完整交付加速。保留普通调度，沿用基准对子进程的 CPU 范围限制。
- [#970](https://github.com/wegamekinglc/calc-flow/pull/970)（[原报告](https://github.com/wegamekinglc/calc-flow/blob/4b454ca129f06da376d2f72607210179aa598cf8/.codex/artifacts/analysis/mean-queue-pages-20261215/README.md)）的进程级 jemalloc 试验未确认改善，保留系统分配器。#958、#966、#968、#970 和 #971 的临时诊断探针均不进入本次计时构建。

## 九次独立实验的原始判断

下表是各分支相对于各自基线的完整交付中位耗时变化，负数表示耗时缩短。九次独立实验都没有确认端到端改善。分支间输入批次划分、诊断方式和基线存在差异，其中 #963 带线程探针。不能按这里的数字对实现排名或预估组合收益。

| PR  | 2T     | 4T      | 2T limited |
|-----|--------|---------|------------|
| 952 | +1.81% | +42.12% | -1.58%     |
| 958 | -4.72% | -7.51%  | +3.57%     |
| 963 | -5.55% | -8.23%  | -11.50%    |
| 964 | -0.67% | +4.57%  | -4.74%     |
| 965 | -0.14% | +2.60%  | +0.95%     |
| 966 | -4.06% | -2.56%  | -15.84%    |
| 968 | -7.03% | -3.42%  | -11.28%    |
| 970 | +8.94% | +13.80% | +7.74%     |
| 971 | -1.28% | -4.21%  | -3.94%     |

[历史明细](historical.csv)保留各次实验所有端到端组的中位数、p95、两轮区间和判定，并按提交与文件路径定位原始统计。此表仅汇总已完成的实验，不包含本次新采集的样本。

## 同一主干构建的双线程与四线程表现

从 #970 和 #971 的普通基线样本分别复算双线程到四线程的加速比。两次基线和本轮对照使用[同一份原生扩展](verification.md)，均为 64 个键的两批 SMA20，每批 524,288 行。每组各 20 次正式执行。普通双线程和四线程都可使用四个物理核，限双核列单独列示。时间为中位数，单位为毫秒。

| 来源 | 2T     | 4T    | 限双核 2T | 2T 耗时 / 4T 耗时 |
|------|--------|-------|-----------|-------------------|
| #970 | 9.507  | 9.181 | 9.756     | 1.035             |
| #971 | 10.419 | 9.436 | 11.719    | 1.104             |

这两次主干测量中，四线程相对普通双线程的增益有限。#970 另做的带探针诊断发现，40 次四线程第二批中，有 14 次由同一工作线程领取多份任务。在这 14 次中，均有等待线程到最后一份任务出队仍未返回。#971 中，首次主动让出时，队首任务已经等待约 1.093 毫秒（中位数）。这些观察说明工作分配不均会限制并行度，单独改变让出时机尚未证实能改善完整交付。表中的跨线程比值仅描述主干，不用于判定六项组合的收益。
