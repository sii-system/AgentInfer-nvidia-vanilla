# 实例内组批

[scheduler.h](scheduler.h) 定义 BatchScheduler、BatchPlan、RuntimeRequest 和 RequestSlot；[scheduler.cpp](scheduler.cpp) 实现 ContinuousBatchScheduler。

默认 decode 优先，受 max_batch_size 限制；剩余 token budget 做 chunked prefill。缓存不足先淘汰，再抢占无在途引用的请求并重算。BatchPlan 只保存 CPU token、位置、来源、采样行和缓存组映射，不提交 GPU 操作。

每个 sample_slot 按顺序退休一个非负 token。取消、EOS、stop 和长度终止先标记状态；最后一个在途计划退休后才能插入完整前缀、释放请求槽和缓存引用。

启用单步 MTP/top-k=1 时，decode 计划按验证宽度预留 input ids，`speculative_widths` 与 sample_slots 对齐。`finish` 接受尾部 -1 padding，只退休接受的前缀与 target 修正 token；被拒绝的草稿必须回滚 cursor/issued。EOS 和 max_tokens 先于后续草稿生效。

逻辑缓存见 [cache](../cache/AGENTS.md)，编排接口见 [executor](../executor/AGENTS.md)，派生步骤见 [扩展指南](../../docs/extending.md)。构建目标为 infer_scheduler 和 _scheduler。
