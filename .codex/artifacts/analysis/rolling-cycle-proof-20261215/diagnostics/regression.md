# 旧指标状态预算回归

在 056d28af 上，test_legacy_finalization_peak_rejection_preserves_pending_rows_for_retry 在接收四行数据时失败。原测试为 128 行、4,096 字节的预算，要求先接受四行，在 on_end 时拒绝超额的最终结果，增加预算后可重试并交付四行。实际 process_data 返回峰值需要 4,132 字节。三个任务在同一行报错。

- [Linux Rust 测试](https://github.com/wegamekinglc/calc-flow/actions/runs/49540923562/job/152529747994)
- [Linux 覆盖率测试](https://github.com/wegamekinglc/calc-flow/actions/runs/49540923562/job/152529883253)
- [Windows Rust 测试](https://github.com/wegamekinglc/calc-flow/actions/runs/49540923569/job/152529706699)

[计费函数](../../../../../crates/calc-flow/src/operator/rolling/indicators/footprint_state.rs)按 RollingStreamState 内存布局计算每份状态。即使没有有序数据，内嵌的可选周期证明也会扩大结构体。修复应让这个临时优化与可提交状态分开，保留原有计费和集成测试。

修复将证明放在 RollingOperator 上。保持每个算子至多一个弱引用，只在有序输入预算检查通过后替换，路由前取走，出错重新排队、清空有序缓冲、重置或成功恢复时丢弃。不扩大 RollingStreamState，不修改预算公式或集成测试。

## 定向复验

在 09994d60 执行以下命令，四项单元测试与两项集成测试均通过。包括触发本次修复的原测试。原测试仍然要求在 4,096 字节下接收成功、最终交付前拒绝、放宽预算后无损重试。

```bash
cargo test --locked --offline -p calc-flow --features benchmark-internals \
  --test rolling_indicators --lib -- \
  ordered_mean_checks_the_utf8_cycle_once_per_complete_batch \
  queued_key_cycles_are_not_interchangeable_at_the_same_length \
  test_legacy_finalization_peak_rejection_preserves_pending_rows_for_retry \
  test_legacy_indicator_capture_credit_survives_reset_until_last_snapshot_owner_drops \
  ordered_rolling_history_budget_failure_restores_records_for_retry \
  layout7_restore_matches_uninterrupted_bits_and_rejects_old_layouts
```
