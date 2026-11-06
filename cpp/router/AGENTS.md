# 跨实例路由

- [router.h](router.h)：Router 基类与 LeastLoadedRouter 默认策略。
- [router.cpp](router.cpp)：UID 归属、等待队列、实例额度和取消处理。
- [main.cpp](main.cpp)：独立进程入口，构建目标为 infer_router。

默认选择未退休请求最少的实例，同负载轮转。所有实例满额时按优先级排队，同优先级 FIFO。请求分配后固定实例。

detokenizer 的 complete 才归还额度；API close/cancel 与 complete 都收到后才清理 UID。Router 不组 batch，也不做实例内 GPU 编排。

字段看 [common](../common/AGENTS.md)，实例执行看 [executor](../executor/AGENTS.md)，生命周期看 [运行时说明](../../docs/runtime.md)。
