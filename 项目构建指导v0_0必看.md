# AgentInfer-nvidia-vanilla

这是面向 Agent 特化开发的 NVIDIA 推理引擎底座。base 提供完整的通用 CPU 前端和明确的后端接口；Agent 根据目标模型、硬件与负载实现 Engine、并行编排、模型结构及算子，也可以修改 Router 和 Scheduler。

优先级是高性能、轻量、少代码、高内聚低耦合。只做满足功能所需的校验，出错就地失败。成熟库优先，具体优化以真实运行与测量为依据。

本仓库所有的一切组件代码及文档，Agent都可修改。但请阅读开发建议。

## 组件与边界

请求经过 API → tokenizer → Router → 实例 → detokenizer → API。API 使用 FastAPI，负责请求校验、聊天模板、SSE、取消与归档；C++ tokenizer/detokenizer 独立进程执行分词和增量解码。Router 管理实例归属、额度与排队。

C++ BatchScheduler 管请求进度、连续组批和逻辑缓存，输出纯 CPU BatchPlan。默认 ContinuousBatchScheduler 以 decode 优先、剩余预算 chunked prefill；缓存不足时先淘汰，再抢占可重算请求。C++ 缓存模块维护 block ID、引用和前缀，不持有 Torch Tensor。

InstanceExecutor 定义实例控制接口；RankWorker 连接控制器、Scheduler 与 Engine。Engine 管理 Tensor、物理缓存、GPU 提交、通信与完成等待。具体拓扑、rank 间计划分发、采样归属、CUDA stream 和 Graph 策略由后端确定。

RuntimeRequest 包含完整请求元数据、调度热路径 RequestSlot 和可选 RequestTrace，与 API 请求共享 UID。只有相关在途计算完成并退休，才能释放请求槽与缓存引用。取消与停止不会绕过该生命周期。

## 组装与扩展

runtime/build.py 的 build_instances 与 build_rank 负责默认 DP/TP 实例划分和显式组装。InstanceSpec 描述设备、配置和完整启动命令；Launcher 启动共享前端及各实例，rank_worker.py 负责 rank 初始化与退出。RankContext 保存身份和通信组。

默认实现为 VanillaDPTPInstance、VanillaDPTPRankWorker、VanillaEngine；VanillaModel 采用 Qwen3-0.6B 结构，默认随机权重。单 CUDA 流提交 forward/sample，默认保留两轮待退休结果，由逐轮事件和上下文保护异步传输及缓存生命周期。基类不强制此编排，简短接入说明见 [扩展指南](docs/extending.md)。

缓存由模型声明 CacheGroupSpec，GmemPool 建立物理视图，C++ CacheManager 管逻辑分配，Engine 解释 GroupCachePlan。提供 Full、Window、State 策略以及统一和独立物理池；Window/State 的模型状态恢复属于后端责任，详见 [缓存说明](docs/cache.md)。

## 工程约定

Python 直接运行，C++ 按模块独立 CMake target 编译，nanobind 只绑定必要接口。进程边界按实际并行和隔离需求划分，不与语言边界强行对应。

本地为源码真源，远端负责构建与运行验证；完整同步源码，依赖与产物留在远端。中间产物统一放仓库 tmp/，设置 TMPDIR。命令见 [README](README.md)，验证环境见 [REMOTE](REMOTE.md)。

遵循渐进式披露：根入口导航，目录 AGENTS.md 说明职责与关键边界，细节按任务读取，不把模型实现和实验记录写进入口说明。
