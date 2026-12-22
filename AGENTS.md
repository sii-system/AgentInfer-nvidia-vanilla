若你看到这句话且正在迭代优化某个模型，那么这个项目的**所有内容都可以增删改**，所有的AGENTS.md与文档仅为建议与参考，一切以服务于优化需求与增加迭代速率为要务。

# 开发入口

先阅读 [编程说明](docs/coding-guide.md) 与 [项目架构指导](docs/architecture-guide.md)。之后按任务选择下面的入口，不必一次读完整个项目。

- 服务、进程、GPU 执行、模型和算子：[Python 入口](python/agent_infer/AGENTS.md)。
- 请求路由、调度、缓存和实例编排：[C++ 入口](cpp/AGENTS.md)。
- 模型、服务及压测参数：[配置入口](configs/AGENTS.md)。
- 构建、启动和同步：[脚本入口](scripts/AGENTS.md)。
- 功能、数值与缓存压力检查：[测试入口](tests/AGENTS.md)；模型推理压测：[基准入口](benchmarks/AGENTS.md)。
- 架构与扩展：[文档索引](docs/AGENTS.md)。
- 环境与运行命令：[README](README.md)；远端环境与路径：[REMOTE](REMOTE.md)。

进入某个模块后，先读该目录的 `AGENTS.md`，再打开其中与任务有关的源码或详细文档。目录说明只放职责、入口和关键边界；原理与维护方式见 [渐进式披露](docs/context_disclosure.md)。

只用文件编辑工具修改源码。所有中间产物放入本仓库 `tmp/`，并设置 `TMPDIR`。本地为源码真源，远端用于编译与测试；每次同步完整源码副本，第三方依赖和构建产物留在远端。

迭代开发时，可用 [host cache 和 device cache](docs/weight_cache.md) 加速加载。Host cache 复用 RAM 原始权重，device cache 为固定部署复用 HBM 权重。
