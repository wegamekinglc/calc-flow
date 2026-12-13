# Streaming Engine 第二轮优化与性能验证

2026 年 12 月 13 日完成八项流式优化，14 日汇总性能与回归验证。千万行四线程输入下，投影、分组、Join 和 SMA20 的中位耗时分别下降 **50.58%、53.63%、27.10% 和 9.88%**。这些数字来自八个分支合在一起的比较。单项效果见[独立分支测量](#独立分支测量)。窗口分组的两项回退是在完整工作流之后用独立对照确认的，详见[窗口分组的回退与修复](#窗口分组的回退与修复)。

[#886](https://github.com/wegamekinglc/calc-flow/pull/886) 对匹配的 Float64 乘加投影只遍历一次 Arrow 数组，乘法和加法仍分别舍入。无符号取余仅在除数已证明是非零的二次幂时才改用位掩码。千万行单线程投影从 36.27 ms 降至 22.94 ms。过滤和 1,024 行小批量投影未确认提速，原始结果全部保留。

## 下一步最值得测的路径

1. **窗口聚合优先。** 千万行四线程 `window_sum` 仍需 1,098.5 ms，DataFusion 和 Polars 分别为 214.4 和 239.8 ms。分块输出降低了首块保留内存，整体耗时仍无确定结论。建议先分开测量 `window.rs` 中的行级分组查找、窗口分配和闭窗输出，区分高基数、多窗口和周期键。独立检查小批量回退路径，可避免大批量平均值掩盖问题。
2. **先核实并行开销。** 四线程分组耗时接近单线程，Join 在该组测量中四线程还慢于单线程。建议先按批次分解路由、任务交接和输出合并耗时，再决定分片阈值。将管理式分片与常规流式路径分别验证，保持检查点和恢复约束。
3. **按阶段优化尾延迟。** SMA20 中位耗时低于 Polars 和 Finance-Python，仍高于 TA-Lib。独立水位测试的 p95 上升。优先定位水位到输出这段时间里的分配和实体查找，再检查小批次的 Python 导出及背压。把这几段与全量吞吐分开报告。

## 集成基准

[完整工作流](https://github.com/wegamekinglc/calc-flow/actions/runs/49083754100)以 `f5fddfd69b33afd0c9956d0fb43d50794aeabe56` 为基线，在 `08e9e7877cdb2fdf3ccd4e311573257a052ae5ba` 上同时验证八个性能分支。共收录 1,548 项，1,517 项正常，21 项受环境或适配条件限制，10 项未支持。后两类均属于连接器比较，涉及环境、测试数据或后端能力限制。各项保留原因，不参与提速判断。[逐项索引](suite-cases.csv)包含状态、后端、正确性、耗时、区间、有记录的峰值内存与限制说明。[计时序列](suite-series.csv)保留除 Python 专项外各场景的原始秒数，两列按轮次分组。Python 专项原始计时在完整归档中。原始文件见 [GitHub 归档](https://github.com/wegamekinglc/calc-flow/actions/runs/49083754100/artifacts/16683941256)，保留期 30 天，校验值见[来源记录](provenance.json)。

| Group                 | Paired | Improved | No confirmed regression | Inconclusive | Regression |
|-----------------------|--------|----------|-------------------------|--------------|------------|
| All                   | 622    | 18       | 235                     | 369          | 0          |
| Stream engines + warm | 306    | 17       | 91                      | 198          | 0          |
| Stream operators      | 60     | 0        | 35                      | 25           | 0          |

### 主要场景

时间单位为毫秒。p95 对应候选版本。1T、4T 分别表示单线程和四线程，1M、10M 分别表示百万行和千万行。`warm` 统计预热后追加，`rust` 采用算子自己的计时边界，不能与端到端吞吐直接换算。

| Case                                                    | Base ms   | Head ms   | p95 ms    | Δ p50   | Verdict                 |
|---------------------------------------------------------|-----------|-----------|-----------|---------|-------------------------|
| 1M 1T projection                                        | 2.3498    | 1.2433    | 1.2948    | -47.09% | improved                |
| 1M 4T projection                                        | 2.3909    | 1.3534    | 3.2325    | -43.39% | inconclusive            |
| 10M 1T projection                                       | 36.2743   | 22.9400   | 36.8093   | -36.76% | improved                |
| 10M 4T projection                                       | 58.0711   | 28.6973   | 38.8516   | -50.58% | improved                |
| 1M 1T filter                                            | 3.0942    | 2.9157    | 3.2124    | -5.77%  | no-confirmed-regression |
| 1M 4T filter                                            | 3.4371    | 3.3690    | 4.4800    | -1.98%  | inconclusive            |
| 10M 1T filter                                           | 61.0182   | 59.6656   | 61.1618   | -2.22%  | no-confirmed-regression |
| 10M 4T filter                                           | 57.7684   | 53.4543   | 64.3479   | -7.47%  | inconclusive            |
| 1M 1T join                                              | 20.8884   | 15.5431   | 15.9741   | -25.59% | improved                |
| 1M 4T join                                              | 22.8337   | 17.8973   | 22.1993   | -21.62% | improved                |
| 10M 1T join                                             | 276.4247  | 197.2187  | 223.1242  | -28.65% | improved                |
| 10M 4T join                                             | 311.7574  | 227.2757  | 245.0130  | -27.10% | improved                |
| 1M 1T group_by                                          | 17.8892   | 7.2220    | 9.2775    | -59.63% | improved                |
| 1M 4T group_by                                          | 18.0578   | 7.9017    | 10.7699   | -56.24% | improved                |
| 10M 1T group_by                                         | 240.5992  | 111.5151  | 114.5348  | -53.65% | improved                |
| 10M 4T group_by                                         | 239.5414  | 111.0741  | 124.6231  | -53.63% | improved                |
| 1M 1T sma20                                             | 29.8682   | 27.7107   | 29.5784   | -7.22%  | no-confirmed-regression |
| 1M 4T sma20                                             | 32.1743   | 28.5211   | 31.0899   | -11.35% | no-confirmed-regression |
| 10M 1T sma20                                            | 456.2556  | 421.8745  | 443.7923  | -7.54%  | no-confirmed-regression |
| 10M 4T sma20                                            | 451.4722  | 406.8816  | 434.3798  | -9.88%  | improved                |
| 1M 1T window_sum                                        | 55.9956   | 57.4621   | 59.6422   | +2.62%  | inconclusive            |
| 1M 4T window_sum                                        | 61.0509   | 62.4330   | 76.3131   | +2.26%  | inconclusive            |
| 10M 1T window_sum                                       | 1072.3538 | 1091.1712 | 1145.8550 | +1.75%  | inconclusive            |
| 10M 4T window_sum                                       | 1056.4690 | 1098.5355 | 1148.7003 | +3.98%  | inconclusive            |
| warm/1000000/64/sma20                                   | 0.6117    | 0.5850    | 0.6828    | -4.36%  | inconclusive            |
| rust/stream_join_perf/join/checkpoint/capture_dirty_20k | 323.2427  | 263.9676  | 275.7147  | -18.34% | informational           |

### 开源实现对照

下表为相同输入规模下的中位毫秒数。除区间 Join 使用百万行外均为千万行。Calc Flow 按流式运行器测量，其他库按仓库适配器执行。不同引擎的状态、进度、输出和回压契约不同。横向数值用于定位差距，版本提速只比较 Calc Flow 自己的配对基线。空项表示本场景没有可比数据。

| Workload           | Base 4T  | CF 1T    | CF 4T    | Polars 1T | Polars   | DataFusion | TA-Lib  | Finance-Python |
|--------------------|----------|----------|----------|-----------|----------|------------|---------|----------------|
| projection         | 58.071   | 22.940   | 28.697   | 32.070    | 17.141   | 25.757     | —       | —              |
| filter             | 57.768   | 59.666   | 53.454   | 40.091    | 19.579   | 149.012    | —       | —              |
| group_by           | 239.541  | 111.515  | 111.074  | 141.031   | 74.064   | 57.007     | —       | —              |
| join               | 311.757  | 197.219  | 227.276  | 221.826   | 107.525  | 103.853    | —       | —              |
| asof_join          | 716.283  | 669.741  | 734.735  | 1000.959  | 533.121  | 8615.339   | —       | —              |
| interval_join (1M) | 215.650  | 222.940  | 223.420  | 1313.364  | 534.478  | 386.961    | —       | —              |
| window_sum         | 1056.469 | 1091.171 | 1098.535 | 511.355   | 239.760  | 214.374    | —       | —              |
| sma20              | 451.472  | 421.874  | 406.882  | 1680.586  | 747.935  | 3645.031   | 314.112 | 8311.285       |
| dual_sma           | 592.903  | 565.618  | 587.339  | 1959.859  | 870.996  | 4747.616   | 336.866 | 12418.070      |
| argmax64           | 407.832  | 409.965  | 405.312  | 5547.692  | 2463.997 | 17830.861  | —       | 10663.733      |
| cs_mean            | 142.979  | 138.410  | 141.199  | 380.328   | 151.594  | 468.860    | —       | 9381.516       |

### 所有确认改善的项目

| Case                                       | Base ms  | Head ms  | p95 ms   | Δ p50   | Verdict  |
|--------------------------------------------|----------|----------|----------|---------|----------|
| engines/100000/calc-flow-sql-1t/projection | 0.5369   | 0.4504   | 0.6632   | -16.13% | improved |
| engines/100000/1T group_by                 | 2.0882   | 1.0427   | 1.4765   | -50.07% | improved |
| engines/100000/1T join                     | 2.3164   | 1.7616   | 1.9029   | -23.95% | improved |
| engines/100000/1T projection               | 0.3992   | 0.3116   | 0.3756   | -21.94% | improved |
| engines/100000/4T group_by                 | 2.2275   | 1.1313   | 1.4320   | -49.21% | improved |
| engines/100000/4T join                     | 2.6808   | 2.0564   | 2.5795   | -23.29% | improved |
| 1M 1T group_by                             | 17.8892  | 7.2220   | 9.2775   | -59.63% | improved |
| 1M 1T join                                 | 20.8884  | 15.5431  | 15.9741  | -25.59% | improved |
| 1M 1T projection                           | 2.3498   | 1.2433   | 1.2948   | -47.09% | improved |
| 1M 4T group_by                             | 18.0578  | 7.9017   | 10.7699  | -56.24% | improved |
| 1M 4T join                                 | 22.8337  | 17.8973  | 22.1993  | -21.62% | improved |
| 10M 1T group_by                            | 240.5992 | 111.5151 | 114.5348 | -53.65% | improved |
| 10M 1T join                                | 276.4247 | 197.2187 | 223.1242 | -28.65% | improved |
| 10M 1T projection                          | 36.2743  | 22.9400  | 36.8093  | -36.76% | improved |
| 10M 4T group_by                            | 239.5414 | 111.0741 | 124.6231 | -53.63% | improved |
| 10M 4T join                                | 311.7574 | 227.2757 | 245.0130 | -27.10% | improved |
| 10M 4T projection                          | 58.0711  | 28.6973  | 38.8516  | -50.58% | improved |
| 10M 4T sma20                               | 451.4722 | 406.8816 | 434.3798 | -9.88%  | improved |

### 需关注的观测

以下为按块计时标记为 `informational-slowdown` 的项目。这些项目与交替配对的回退判定分开统计。

| Case                                                                                                          | Base ms | Head ms | p95 ms  | Δ p50   | Verdict                |
|---------------------------------------------------------------------------------------------------------------|---------|---------|---------|---------|------------------------|
| python-nightly/benchmarks/test_array_kernel.py::test_backend_kernel[nightly-array_elementwise-numpy]          | 2.8427  | 3.2530  | 3.3378  | +14.43% | informational-slowdown |
| python-nightly/benchmarks/test_array_provider.py::test_provider_boundary[nightly-array_transpose_reshape-jax] | 0.3800  | 0.3806  | 0.4329  | +0.16%  | informational-slowdown |
| python-nightly/benchmarks/test_native_array.py::test_native_array_expr_collect[nightly]                       | 15.5604 | 19.0359 | 19.9644 | +22.34% | informational-slowdown |
| python-nightly/benchmarks/test_native_array.py::test_native_eager[nightly-elementwise]                        | 11.8400 | 14.6906 | 19.0685 | +24.08% | informational-slowdown |
| python-overhead/benchmarks/test_array_kernel.py::test_backend_kernel[overhead-array_elementwise-jax]          | 0.0535  | 0.0547  | 0.0711  | +2.32%  | informational-slowdown |
| python-overhead/benchmarks/test_native_array.py::test_native_eager[overhead-elementwise]                      | 0.0222  | 0.0285  | 0.0311  | +28.62% | informational-slowdown |
| python-overhead/benchmarks/test_native_array.py::test_native_eager[overhead-sum]                              | 0.0090  | 0.0104  | 0.0110  | +15.67% | informational-slowdown |
| python-small/benchmarks/test_native_array.py::test_native_array_expr_collect[small]                           | 0.6888  | 0.7519  | 0.7806  | +9.17%  | informational-slowdown |
| python-small/benchmarks/test_native_array.py::test_native_eager[small-axis_mean]                              | 0.0351  | 0.0400  | 0.0422  | +14.13% | informational-slowdown |
| python-small/benchmarks/test_native_array.py::test_native_eager[small-elementwise]                            | 0.1223  | 0.1740  | 0.1851  | +42.29% | informational-slowdown |
| python-small/benchmarks/test_native_array.py::test_native_eager[small-sum]                                    | 0.0461  | 0.0591  | 0.0741  | +28.35% | informational-slowdown |
| python-small/benchmarks/test_native_array.py::test_native_ingestion[small-arrow]                              | 0.0019  | 0.0027  | 0.0037  | +36.85% | informational-slowdown |
| python-standard/benchmarks/test_array_ownership.py::test_batch_ownership[standard-numpy]                      | 0.0225  | 0.0277  | 0.0323  | +23.29% | informational-slowdown |
| python-standard/benchmarks/test_native_array.py::test_native_array_expr_collect[standard]                     | 2.0700  | 2.3117  | 2.4410  | +11.68% | informational-slowdown |
| python-standard/benchmarks/test_native_array.py::test_native_eager[standard-elementwise]                      | 1.1088  | 1.5187  | 1.5525  | +36.97% | informational-slowdown |
| rust/m4_state_window/dense/tumbling_65536_rows_16_groups                                                      | 2.3834  | 2.6193  | 2.6843  | +9.90%  | informational-slowdown |
| rust/stream_asof_eviction/all_expired_65536                                                                   | 3.9855  | 4.5153  | 4.9806  | +13.29% | informational-slowdown |
| rust/stream_asof_perf/skew_8192                                                                               | 0.4026  | 0.4312  | 0.4566  | +7.12%  | informational-slowdown |
| rust/stream_window_groups/composite_4_hopping_sum                                                             | 3.1527  | 3.4415  | 3.5285  | +9.16%  | informational-slowdown |
| rust/stream_window_groups/composite_4_tumbling_five                                                           | 2.9951  | 3.4166  | 3.5211  | +14.07% | informational-slowdown |
| rust/stream_window_groups/composite_4_tumbling_sum                                                            | 2.4589  | 2.8784  | 2.9349  | +17.06% | informational-slowdown |
| rust/stream_window_groups/composite_8192_tumbling_sum                                                         | 7.5823  | 8.2753  | 9.4074  | +9.14%  | informational-slowdown |
| rust/stream_window_groups/integer_4_hopping_five                                                              | 4.0657  | 4.3957  | 4.4697  | +8.12%  | informational-slowdown |
| rust/stream_window_groups/integer_4_hopping_sum                                                               | 2.9358  | 3.2409  | 3.3413  | +10.39% | informational-slowdown |
| rust/stream_window_groups/integer_4_tumbling_five                                                             | 2.9094  | 3.4309  | 3.6986  | +17.92% | informational-slowdown |
| rust/stream_window_groups/integer_4_tumbling_sum                                                              | 2.3795  | 2.8652  | 3.1750  | +20.41% | informational-slowdown |
| rust/stream_window_groups/integer_8192_tumbling_sum                                                           | 7.1087  | 8.6722  | 9.4092  | +21.99% | informational-slowdown |
| rust/stream_window_groups/string_4_hopping_five                                                               | 3.8181  | 4.2362  | 4.3097  | +10.95% | informational-slowdown |
| rust/stream_window_groups/string_4_hopping_sum                                                                | 2.6820  | 3.1121  | 3.1601  | +16.04% | informational-slowdown |
| rust/stream_window_groups/string_4_tumbling_five                                                              | 2.6432  | 3.0764  | 3.1467  | +16.39% | informational-slowdown |
| rust/stream_window_groups/string_4_tumbling_sum                                                               | 2.0991  | 2.5303  | 2.5928  | +20.54% | informational-slowdown |
| rust/stream_window_groups/string_8192_hopping_sum                                                             | 11.6824 | 12.9349 | 13.8070 | +10.72% | informational-slowdown |

## 窗口分组的回退与修复

完整工作流有 32 项按块计时的变慢提示，其中 14 项集中在 `stream_window_groups`。选取四项做独立交替对照，每项使用 100,000 行，保留空键和空聚合值，绑定单核。每轮在两个新进程中预热，先验证完整输出和检查点恢复，再交替执行 20 对，第二轮调换起始顺序。每次测量都验证全部输出。主指标为 `process_data` 和 `on_end` 的耗时之和。另用百万行四线程 `group_by` 检查周期字符串键的原始收益。

- `diagnosis` 从原始基线 `f5fddfd6` 到集成版本 `08e9e787`。四组整型键和含空值字符串键分别慢 14.32% 和 10.78%，两轮均确认回退。两项主要慢在输入处理。
- `repair` 以 `08e9e787` 为基线，`overall` 以 `f5fddfd6` 为基线。每组对照分别测量基线，判断改动效果时只使用同行的配对差值。各列时间为毫秒，区间为百分比。
- `fallback` 对应未采用的中间提交 `a622c8d6`。提前排除不适用的键类型，并把两段逐行解析合成按范围调用。编译产物中整数键读取变成单独的逐行调用，与原始基线相比，整型四组慢 78.93%。这版未单独合并。
- `revised` 对应 [#895](https://github.com/wegamekinglc/calc-flow/pull/895) 的 `7a0b2ce6`。复用前核对完整整数键、有效位和第二列，顺序改变时重新查表。每个批次的工作区最多额外记录 4,096 个整数键和上一个键，不写入检查点。8,192 组测试跨过了这个上限。窗口起点匹配后，单窗口可直接读取槽位。与出现回退的版本相比，四个输入的总耗时均确认改善。与原始基线相比，8,192 组总时间未确认回退，但单独的结束阶段仍回退 14.05%。
- [#896](https://github.com/wegamekinglc/calc-flow/pull/896) 处理这个关窗问题。所有窗口成功输出后，若各项标记都表示本轮新建且与刚移除的窗口数相同，可以整批清除标记。部分关闭、稀疏标记表和已持久化的窗口仍逐项处理。
- `close-only` 对比发布主干 `4bc89d06` 合入 #895 形成的树 `53bd7a46` 和再加入 #896 初版 `3a507d49` 后的树 `56d93151`。`overall-close` 从原始基线到后一棵树。标注 `(close)` 的行只计结束阶段，是这次关窗修复的主要指标。其他行仍为总耗时。
- 整批清理把 8,192 组的关窗耗时降低了 16.37%，但总耗时回退 12.91%。检查发布构建发现每列整数值读取从循环中拆出。#896 在 `b4db5efb` 将该函数内联。`final-only` 与 `overall-final` 分别从 `53bd7a46` 和原始主干对照最终树 `02830978`。

[全部原始测量](window-samples.csv)包含 3,040 条观测。[分阶段统计](window-metrics.csv)包含输入、关闭与合计耗时的两轮区间。[校验记录](provenance.json)包含每个版本的程序哈希、预热检查点和恢复校验。Rust 驱动沿用仓库 `stream_window_groups` 的原始输入、结果检查和计时范围，增加进程间交替调度。两轮预热均验证恢复，计时样本逐次验证输出。所有验证使用相同 release 配置。

### 最终修复结果

对比含 #895 的主干，#896 把 8,192 组的关窗耗时从 1.7990 ms 降至 1.5498 ms，下降 **13.85%**。四个场景的总耗时均无确认回退。将两个修复一同与原始基线比较，整型四组和组合键重叠窗口总耗时分别下降 **28.40% 和 20.83%**。含空值字符串四组和整型 8,192 组分别下降 4.28% 和 7.74%，未达到确认改善的标准。小规模关窗的单独计时仍有不确定性。四项复核覆盖本次改动的主要路径，其余按块计时的提示没有逐一配对复核。

| Phase            | Workload                  | Base ms | Head ms | Base p95 | Head p95 | Δ p50   | Round 1 (%)       | Round 2 (%)      | Verdict                 |
|------------------|---------------------------|---------|---------|----------|----------|---------|-------------------|------------------|-------------------------|
| diagnosis        | integer_4_tumbling_sum    | 1.7291  | 1.9768  | 2.0028   | 2.3076   | +14.32% | [+11.08, +16.97]  | [+10.41, +16.83] | regression              |
| diagnosis        | string_4_tumbling_sum     | 1.5999  | 1.7724  | 1.8331   | 2.2495   | +10.78% | [+7.85, +15.08]   | [+8.04, +14.27]  | regression              |
| diagnosis        | composite_4_hopping_sum   | 2.2726  | 2.4417  | 2.9932   | 2.8794   | +7.44%  | [+4.18, +12.34]   | [+0.21, +11.28]  | inconclusive            |
| diagnosis        | integer_8192_tumbling_sum | 6.6318  | 7.1563  | 8.1954   | 7.8490   | +7.91%  | [-2.84, +10.63]   | [+4.45, +9.20]   | inconclusive            |
| repair-fallback  | integer_4_tumbling_sum    | 1.6421  | 2.4259  | 1.7381   | 2.5773   | +47.73% | [+43.89, +47.08]  | [+45.12, +50.03] | regression              |
| repair-fallback  | string_4_tumbling_sum     | 1.5929  | 1.5468  | 1.6924   | 1.6335   | -2.89%  | [-4.70, -1.66]    | [-5.21, -1.51]   | no-confirmed-regression |
| repair-fallback  | composite_4_hopping_sum   | 1.9835  | 3.2311  | 2.2256   | 3.6250   | +62.90% | [+59.68, +69.18]  | [+56.06, +64.38] | regression              |
| repair-fallback  | integer_8192_tumbling_sum | 6.2025  | 7.5379  | 6.8685   | 8.5857   | +21.53% | [+15.39, +22.28]  | [+17.87, +25.34] | regression              |
| overall-fallback | integer_4_tumbling_sum    | 1.4355  | 2.5684  | 1.5285   | 2.8936   | +78.93% | [+90.68, +101.12] | [+62.61, +69.60] | regression              |
| overall-fallback | string_4_tumbling_sum     | 1.4094  | 1.5321  | 1.5097   | 1.6336   | +8.70%  | [+5.42, +10.69]   | [+5.76, +10.05]  | regression              |
| overall-fallback | composite_4_hopping_sum   | 1.8647  | 3.2298  | 2.1365   | 3.4971   | +73.21% | [+70.64, +78.39]  | [+67.03, +73.65] | regression              |
| overall-fallback | integer_8192_tumbling_sum | 5.8040  | 7.4035  | 6.1618   | 8.2372   | +27.56% | [+22.17, +31.07]  | [+25.82, +36.98] | regression              |
| overall-fallback | group_by                  | 18.5251 | 5.5728  | 22.8582  | 7.3640   | -69.92% | [-72.83, -67.85]  | [-72.26, -64.28] | improved                |
| repair-revised   | integer_4_tumbling_sum    | 1.7823  | 1.1524  | 1.9575   | 1.2741   | -35.34% | [-37.75, -33.99]  | [-36.51, -33.26] | improved                |
| repair-revised   | string_4_tumbling_sum     | 1.6493  | 1.4124  | 1.8505   | 1.5249   | -14.36% | [-15.52, -12.27]  | [-16.47, -12.46] | improved                |
| repair-revised   | composite_4_hopping_sum   | 2.1405  | 1.6540  | 2.5248   | 2.0408   | -22.73% | [-26.59, -20.19]  | [-24.63, -19.62] | improved                |
| repair-revised   | integer_8192_tumbling_sum | 6.5692  | 5.8491  | 7.5810   | 6.3370   | -10.96% | [-12.55, -5.51]   | [-14.67, -7.94]  | improved                |
| overall-revised  | integer_4_tumbling_sum    | 1.6177  | 1.1306  | 1.9448   | 1.4923   | -30.11% | [-30.22, -27.24]  | [-33.31, -28.85] | improved                |
| overall-revised  | string_4_tumbling_sum     | 1.4567  | 1.3791  | 1.6567   | 1.5116   | -5.32%  | [-7.08, -1.93]    | [-6.31, -2.78]   | no-confirmed-regression |
| overall-revised  | composite_4_hopping_sum   | 1.9672  | 1.6030  | 2.3510   | 1.9168   | -18.51% | [-22.92, -18.85]  | [-19.66, -15.59] | improved                |
| overall-revised  | integer_8192_tumbling_sum | 5.9607  | 5.7756  | 6.4757   | 6.1556   | -3.11%  | [-8.04, -0.94]    | [-7.12, +4.91]   | no-confirmed-regression |
| overall-revised  | integer_8192 (close)      | 1.6422  | 1.8729  | 1.7532   | 2.0131   | +14.05% | [+10.71, +15.17]  | [+12.18, +18.98] | regression              |
| overall-revised  | group_by                  | 16.6746 | 5.3059  | 19.2659  | 8.0745   | -68.18% | [-70.01, -62.00]  | [-67.89, -64.78] | improved                |
| close-only       | integer_4_tumbling_sum    | 0.9917  | 1.3159  | 1.1309   | 1.4093   | +32.70% | [+29.45, +34.08]  | [+27.44, +31.59] | regression              |
| close-only       | string_4_tumbling_sum     | 1.2296  | 1.3281  | 1.3058   | 1.4346   | +8.01%  | [+6.97, +9.80]    | [+3.71, +8.76]   | inconclusive            |
| close-only       | composite_4_hopping_sum   | 1.5004  | 1.9009  | 1.8158   | 2.2064   | +26.69% | [+24.55, +32.35]  | [+20.28, +31.54] | regression              |
| close-only       | integer_8192_tumbling_sum | 5.0345  | 5.6843  | 5.3420   | 6.0916   | +12.91% | [+10.66, +17.82]  | [+10.89, +14.18] | regression              |
| close-only       | integer_8192 (close)      | 1.6794  | 1.4044  | 1.7836   | 1.4717   | -16.37% | [-16.86, -14.55]  | [-18.25, -13.27] | improved                |
| overall-close    | integer_4_tumbling_sum    | 1.3495  | 1.2821  | 1.4397   | 1.3953   | -5.00%  | [-9.02, -5.56]    | [-7.82, -0.13]   | no-confirmed-regression |
| overall-close    | string_4_tumbling_sum     | 1.2765  | 1.3037  | 1.4040   | 1.5621   | +2.13%  | [+1.02, +3.59]    | [-0.17, +4.43]   | no-confirmed-regression |
| overall-close    | composite_4_hopping_sum   | 2.0393  | 1.9304  | 2.2303   | 2.2830   | -5.34%  | [+7.56, +10.90]   | [-11.26, -6.01]  | inconclusive            |
| overall-close    | integer_8192_tumbling_sum | 5.3230  | 5.8251  | 5.5365   | 6.2717   | +9.43%  | [+5.97, +14.34]   | [+7.51, +11.94]  | regression              |
| overall-close    | integer_8192 (close)      | 1.4830  | 1.4486  | 1.5713   | 1.5725   | -2.32%  | [-7.40, +1.37]    | [-3.98, +1.75]   | no-confirmed-regression |
| final-only       | integer_4_tumbling_sum    | 1.0989  | 1.1005  | 1.2168   | 1.2261   | +0.15%  | [-2.53, +2.31]    | [-3.10, +1.33]   | no-confirmed-regression |
| final-only       | string_4_tumbling_sum     | 1.3437  | 1.3492  | 1.4349   | 1.4349   | +0.41%  | [-0.56, +2.01]    | [-1.51, +1.61]   | no-confirmed-regression |
| final-only       | composite_4_hopping_sum   | 1.6326  | 1.5363  | 1.8995   | 1.7731   | -5.90%  | [-8.32, -4.97]    | [-8.94, -0.33]   | no-confirmed-regression |
| final-only       | integer_8192_tumbling_sum | 5.4516  | 5.2122  | 5.8655   | 5.6612   | -4.39%  | [-6.54, +0.85]    | [-8.10, -1.44]   | no-confirmed-regression |
| final-only       | integer_8192 (close)      | 1.7990  | 1.5498  | 1.9220   | 1.6477   | -13.85% | [-16.65, -13.00]  | [-16.92, -11.19] | improved                |
| overall-final    | integer_4_tumbling_sum    | 1.5027  | 1.0759  | 1.6534   | 1.2200   | -28.40% | [-28.93, -22.44]  | [-31.71, -28.04] | improved                |
| overall-final    | string_4_tumbling_sum     | 1.3993  | 1.3393  | 1.4550   | 1.4714   | -4.28%  | [-5.31, -2.43]    | [-6.74, -2.44]   | no-confirmed-regression |
| overall-final    | composite_4_hopping_sum   | 1.9581  | 1.5502  | 2.2198   | 1.7571   | -20.83% | [-23.47, -18.27]  | [-23.37, -19.23] | improved                |
| overall-final    | integer_8192_tumbling_sum | 5.6521  | 5.2147  | 5.9387   | 5.5461   | -7.74%  | [-10.65, -4.31]   | [-12.14, -4.87]  | no-confirmed-regression |
| overall-final    | integer_8192 (close)      | 1.5848  | 1.5392  | 1.6745   | 1.6322   | -2.88%  | [-3.57, -0.13]    | [-7.05, -1.25]   | no-confirmed-regression |

#895 的 35 项定向测试通过。#896 的窗口与分片测试通过 37 项，高基数长时测试按仓库设置跳过。增加稀疏表保护后，三项新增测试再次通过，覆盖拒绝后重试、部分关闭时数量巧合以及已持久化窗口的删除恢复。最后的内联注解通过 Clippy，并随合并树参与上述配对计时和恢复验证。

## 独立分支测量

固定基线为 `f5fddfd69b33afd0c9956d0fb43d50794aeabe56`。每次只启用一个分支，比较同一输入的基线和候选实现。每个场景运行两轮，每轮启动新进程并预热一次，按 AB、BA 交替计时，第二轮反转起始顺序。每轮追加延迟测 30 对，投影和过滤各 10 对，其余各 20 对。共 340 对、680 条观测，未补样或剔除异常值。

| PR  | Workload          | Metric           | Unit | Base p50  | Head p50  | Base p95  | Head p95  | Δ p50   | Verdict                 |
|-----|-------------------|------------------|------|-----------|-----------|-----------|-----------|---------|-------------------------|
| 884 | SUM 100k          | close            | ms   | 9.3864    | 7.8118    | 12.6154   | 11.6080   | -16.78% | no-confirmed-regression |
| 884 | SUM 100k          | total            | ms   | 33.1192   | 33.8497   | 44.4824   | 43.8367   | +2.21%  | inconclusive            |
| 884 | SUM 100k          | first retained   | B    | 360,452   | 18,948    | 360,452   | 18,948    | -94.74% | improved                |
| 884 | SUM 100k          | peak allocation  | B    | 963,452   | 341,760   | 963,452   | 341,760   | -64.53% | improved                |
| 884 | SUM 100k          | total allocation | B    | 2,083,140 | 785,296   | 2,083,140 | 785,296   | -62.30% | improved                |
| 883 | SMA20 1M + 64     | elapsed          | µs   | 954.7475  | 910.1685  | 2224.9135 | 1474.1590 | -4.67%  | inconclusive            |
| 883 | SMA20 1M + 64     | to_pyarrow       | µs   | 89.0460   | 65.6805   | 128.5332  | 96.3842   | -26.24% | improved                |
| 885 | Join 1M           | elapsed          | ms   | 27.6384   | 19.6104   | 34.4099   | 26.5387   | -29.05% | improved                |
| 886 | Projection 10M    | elapsed          | ms   | 54.3412   | 19.5564   | 706.2523  | 744.0426  | -64.01% | inconclusive            |
| 886 | Filter 10M        | elapsed          | ms   | 57.3581   | 54.7429   | 195.8410  | 117.8641  | -4.56%  | inconclusive            |
| 887 | Group by 1M       | elapsed          | ms   | 15.3229   | 5.4241    | 24.9347   | 7.5953    | -64.60% | improved                |
| 888 | Shards 3 × 262144 | elapsed          | ms   | 34.4902   | 30.7112   | 41.9475   | 34.3831   | -10.96% | improved                |
| 889 | Capture 20k       | elapsed          | ms   | 259.6607  | 215.8249  | 280.0056  | 236.2780  | -16.88% | improved                |
| 890 | SMA20 65536       | watermark        | ms   | 1.8987    | 1.6181    | 2.1199    | 2.9980    | -14.78% | improved                |
| 890 | SMA20 65536       | total            | ms   | 2.1807    | 1.9046    | 2.4141    | 3.4660    | -12.66% | improved                |
| 890 | SMA20 65536       | total allocation | B    | 1,839,401 | 1,315,113 | 1,839,401 | 1,315,113 | -28.50% | improved                |
| 890 | SMA20 65536       | peak allocation  | B    | 1,654,212 | 1,130,436 | 1,654,212 | 1,130,436 | -31.66% | improved                |

### 如何解读数据

- 表中 p50 和 p95 取两轮合并样本。百分比按候选中位数相对基线计算，负值表示耗时或占用下降。判定按仓库的 `paired_round` 与 `_paired_verdict`，两轮区间上界都低于 −5% 才确认改善，两轮下界都大于 +5% 才确认回退。`inconclusive` 不能证明等效或提速。
- [原始观测](local-samples.csv)保留轮次、配对序号、运行顺序、耗时和分配量。[统计表](local-metrics.csv)列出各轮区间，耗时单位为秒，分配量为字节，RSS 为 KiB。[来源记录](provenance.json)列出候选提交、可执行文件和原始 JSON 的 SHA-256。
- Linux 本地环境使用 Rust 1.95.0 release、16 个代码生成单元、关闭 LTO、启用 `benchmark-internals`，Python 场景使用 CPython 3.13.18、PyArrow 24.0.0 和 NumPy 2.5.5。计时进程绑定 CPU 2、4、6、8。投影、过滤和两个 Rust 算子场景用单线程，其他场景用四线程。构建单独计时，九项观测从预热到退出合计约 203.0 秒。
- [窗口输出](https://github.com/wegamekinglc/calc-flow/pull/884)将验证和组装拆为辅助函数并修订文档，本地测量对应拆分前的 `9718fcce`。[分组](https://github.com/wegamekinglc/calc-flow/pull/887)测量的是 `5e0880e8`，之后只修正了切片测试。其余本地测量对应各自记录的独立提交。窗口和 Rolling 分支在后续 CI 验证时还合入了 #891。

### 适用范围与风险

- [Arrow 导出](https://github.com/wegamekinglc/calc-flow/pull/883)在 100 万行历史后追加 64 行，去掉了中间 Python reader 的重复导出。转换耗时下降 26.24%，整次追加仍无确定结论。窗口输出每块至多 512 行，8,192 个周期键。首块保留缓冲区减少 94.74%，输入加关闭总时间没有确认改善。
- [Join](https://github.com/wegamekinglc/calc-flow/pull/885)对每组一行、时间范围完全覆盖的维表省去重复查找。分组场景使用 64 个周期字符串键，完整验证字节、偏移和窗口范围后复用槽位。[四线程分片](https://github.com/wegamekinglc/calc-flow/pull/888)使用三批各 262,144 行，包含中间持久化和终止检查点。两侧开放窗口的检查点均为 6,586 字节，终止纪元均为 2。
- [投影和过滤](https://github.com/wegamekinglc/calc-flow/pull/886)在本地编译仍占用其他核心时测量。投影两侧均有长停顿，第二轮区间为 −97.20% 到 +162.69%。不能将投影中位数的降幅当作已确认提速。过滤也未达到确认标准。
- [检查点](https://github.com/wegamekinglc/calc-flow/pull/889)由 10,000 对匹配构成 20,000 行脏状态。计时包括原生捕获与释放，预热核对恢复。两轮捕获后 RSS 中位数分别从 221,200 降至 186,832 KiB、从 221,996 降至 188,368 KiB。RSS 受分配器复用影响。
- [Rolling](https://github.com/wegamekinglc/calc-flow/pull/890)使用 64 个重复实体、20 行窗口和 1,027 行恢复续流。每行的值及空值与恢复后的输出均通过校验。水位处理出现 3 次 2.99–3.40 ms 的较慢样本，p95 从 2.12 升至 3.00 ms。中位数和分配量下降，尾延迟仍需关注。

## 正确性与交付范围

八个性能分支集成后通过 134 项去重的 Rust 定向测试。工作流启动后，[#891](https://github.com/wegamekinglc/calc-flow/pull/891) 单独修复了等待 Python 回调时可能提前回收任务的问题。强制垃圾回收可在原版本稳定复现。修复将任务保留到完成或取消交接，保留原来的一秒提交等待上限。长期挂起的回调如强持有作业，应显式取消或改用弱引用。

加入该修复后的 `7716c839` 通过 75 项 Python 集成测试，修复分支通过 21 项 PyO3 测试。该版本与 #886 合并提交 `bbd212f4` 的 Git 树均为 `ab883b53`。完整工作流计时对应 `08e9e787`，早于 #891、#895 和 #896。后续窗口测试单独列出。回调生命周期修复只验证正确性。
