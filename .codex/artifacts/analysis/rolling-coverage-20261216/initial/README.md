# 首版记录

候选 `816e0979` 已绑定单列读出、按整页记录撤销、一次借用触及的实体，仍逐行写入窗口。四线程常规方差 p50 相对主干下降 12.4%，两线程下降 11.0%，相对发布版四线程下降 14.6%。大批两线程方差 p50 增加 4.2%。全部五项其他目标算子的 p50 下降 5.7% 至 13.2%。所有负载均未确认端到端提速或回退。首版未单独合并。

- 主干对首版的[汇总](main/summary.csv)、[样本](main/samples.csv)、[执行记录](main/measurement.txt)和[负载](main/load.csv)。
- 发布版对首版的[汇总](release-new/summary.csv)、[样本](release-new/samples.csv)、[执行记录](release-new/measurement.txt)和[负载](release-new/load.csv)。
- [与第二版共用的发布版对主干结果](../release-main/summary.csv)。
