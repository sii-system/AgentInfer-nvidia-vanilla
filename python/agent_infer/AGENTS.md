# Python 入口

Python 连接 HTTP、进程启动与 GPU 后端。C++ 管请求和逻辑缓存，Engine 管 Tensor 与 GPU 提交。

- HTTP、聊天模板、SSE、归档：[api](api/AGENTS.md)。
- 启动、拓扑、组件组装：[runtime](runtime/AGENTS.md)。
- Engine 接口与生命周期：[engine](runtime/engine/AGENTS.md)。
- 缓存规格、物理存储和视图：[cache](runtime/cache/AGENTS.md)。
- 模型接入与权重加载：[models](models/AGENTS.md)。
- 通用采样、归一化和 metadata：[kernels](kernels/AGENTS.md)。
- RAM / HBM 权重缓存与 CUDA IPC：[utils](utils/AGENTS.md)。
- HTTP 压测：[bench](bench/AGENTS.md)。

具体模型和后端按任务实现，接入步骤见 [扩展指南](../../docs/extending.md)。
