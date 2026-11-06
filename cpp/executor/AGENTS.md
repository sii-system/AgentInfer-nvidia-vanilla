# 实例编排接口

[instance_executor.h](instance_executor.h) 定义 InstanceExecutor、RankCommand 和 WorkerResult。ready、next、complete、close 由具体实例实现；阶段顺序、在途深度、跨 rank 分发和结果汇总属于后端。

[instance_executor.cpp](instance_executor.cpp) 的 VanillaDPTPInstance 默认编排 forward → 早期结果退休 → sample，向实例内 ranks 分发有序命令。pending_limit 默认 2，设为 0 时每轮立即退休；空闲时排空结果。

Executor 只持有 CPU 控制数据，不持有 Tensor、CUDA event 或物理显存。GPU 完成等待由 Engine 负责，在途资源由 Worker 与 Scheduler 共同维护。

绑定见 [bindings](../bindings/AGENTS.md)，新增实现见 [扩展指南](../../docs/extending.md)。构建目标为 infer_executor 与 _runtime。
