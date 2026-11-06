# Python / C++ 绑定

- [scheduler_bindings.cpp](scheduler_bindings.cpp)：_scheduler，暴露缓存策略、BatchPlan、BatchScheduler 和默认实现。
- [runtime_bindings.cpp](runtime_bindings.cpp)：_runtime，暴露操作类型、命令、结果、InstanceExecutor、VanillaDPTPInstance 和 RankChannel。

使用 nanobind。协议中的二进制内容按 bytes 传递，不按 UTF-8 字符串解释；Executor 阻塞调用释放 GIL。C++ 派生类添加具体绑定，后端负责组装。

这里只做接口转换。调度逻辑放 [scheduler](../scheduler/AGENTS.md)，编排逻辑放 [executor](../executor/AGENTS.md)，Tensor 与 CUDA 操作放 [Engine](../../python/agent_infer/runtime/engine/AGENTS.md)。
