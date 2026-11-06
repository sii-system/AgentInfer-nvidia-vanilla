# 开发入口

先阅读 [编程说明](编程说明-必看.md) 与 [项目指导](项目构建指导v0_0必看.md)。之后按任务选择下面的入口，不必一次读完整个项目。

- 服务、进程、GPU 执行、模型和算子：[Python 入口](python/agent_infer/AGENTS.md)。
- 请求路由、调度、缓存和实例编排：[C++ 入口](cpp/AGENTS.md)。
- 模型、服务及压测参数：[配置入口](configs/AGENTS.md)。
- 构建、启动和同步：[脚本入口](scripts/AGENTS.md)。
- 功能、数值与缓存压力检查：[测试入口](tests/AGENTS.md)；模型推理压测：[基准入口](benchmarks/AGENTS.md)。
- 架构与扩展：[文档索引](docs/AGENTS.md)。
- 环境与运行命令：[README](README.md)；远端环境与路径：[REMOTE](REMOTE.md)。

进入某个模块后，先读该目录的 `AGENTS.md`，再打开其中与任务有关的源码或详细文档。目录说明只放职责、入口和关键边界；原理与维护方式见 [渐进式披露](docs/context_disclosure.md)。

只用文件编辑工具修改源码。所有中间产物放入本仓库 `tmp/`，并设置 `TMPDIR`。本地为源码真源，远端用于编译与测试；每次同步完整源码副本，第三方依赖和构建产物留在远端。

迭代开发时，若host memory充足，建议使用AgentInfer-nvidia-vanilla/python/agent_infer/utils/weight_cache下的weight cache组件在内存中缓存权重以快速加载。
