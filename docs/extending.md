# 扩展指南

先按职责选择扩展点，保持 CPU 计划与 GPU 资源分离。默认 VanillaDPTPInstance、VanillaDPTPRankWorker 和 VanillaEngine 可直接复用；VanillaModel 采用 Qwen3-0.6B 结构。

| 扩展点 | 实现内容 | 接入位置 |
|---|---|---|
| C++ Router | 继承 Router，实现 choose_instance；改变排队协议时覆盖 run | router/main.cpp |
| C++ BatchScheduler | 实现 accept、next、finish、drain、active、free_pages，或继承 ContinuousBatchScheduler | scheduler_bindings.cpp 与后端组装 |
| C++ InstanceExecutor | 实现 ready、next、complete、close，决定命令时序与结果汇总 | runtime_bindings.cpp 与后端组装 |
| Python RankWorker | 实现 execute、run、close，连接控制器、调度器和 Engine | 后端 build_rank |
| Python Engine | 实现 forward、wait_result、close；sample 等能力按编排需要提供 | 后端 build_rank |
| 缓存 | 声明 CacheGroupSpec；特殊布局继承 GmemPool，特殊保留规则继承 C++ CacheGroup | 模型与后端初始化 |

C++ 派生类添加对应 nanobind 绑定和 CMake 源文件。现有绑定供 Python 调用 C++ 接口，不提供 Python 覆盖 C++ 虚函数的 trampoline。

## 最短接入流程

1. 在 models/ 实现目标模型与权重布局，在 engine/ 实现 Engine，声明缓存组并绑定物理池；无需增加统一模型基类。
2. 实现 InstanceExecutor 与 RankWorker，确定 rank 间命令、计划和结果的传递方式。建议参考 Vanilla 实现的 CPU/GPU 异步重叠：CPU 提前调度并提交后续 forward，延后等待和退休较早结果，以获得较好性能。只有完成本地 GPU 工作，才能将结果交给 Scheduler.finish；提前提交后续计划时保活所有在途资源。
3. 在 runtime/build.py 的 build_rank 替换具体组件；需要其他并行方式时调整 build_instances 和配置校验。
4. 默认启动入口在 rank_worker.py：解析配置、初始化设备与通信组、调用 build_rank、运行 Worker，退出时关闭 Engine 再销毁通信资源。特殊入口可由 InstanceSpec.command 指定。

InstanceSpec 的字段为 instance_id、devices、config、command。command 是完整命令参数 tuple，Launcher 在尾部追加 `--config <实例配置路径>`；后端可选择普通 Python、torchrun 或自己的入口。每实例配置由 Launcher 写入 tmp，并注入 instance_id；后端负责避免通信地址冲突。

前端协议使用 common/request.h 中的 msgpack map。实例从 endpoints(config)["instance"] 接收 Router 的 Envelope，将 Output 发往 detokenize；该输出用于增量文本与最终退休。全部参与进程就绪后，实例向 ready 地址发送十进制 instance_id。实例内部可使用 RankCommand/WorkerResult，具体通信由实现决定。

## 必须保留的边界

- Scheduler 输出 BatchPlan：tokens、sources、positions、qo_indptr、采样行及各组逻辑映射。负 token 表示 decode 输入，sources 对应请求槽，后端取得上一轮结果；每个 sample_slot 按顺序返回一个非负 token。
- Engine 持有 Tensor、GPU metadata、物理缓存、异步源缓冲和完成事件。forward 的返回值是后端自定的逐轮上下文；wait_result 等待对应轮次，read=False 的含义由后端约定。
- 取消后仍需排空在途工作，最后一次退休才释放 slot 和 block。Window/State 的清零、更新与恢复由后端实现；没有恢复策略时从头计算。

验证按真实模型数值、缓存跨轮生命周期、取消/容量、并行一致性及 eager/graph 对照展开，再经正常 API 检查生成与 SSE。性能优化需记录模型、设备、负载和计时边界。
