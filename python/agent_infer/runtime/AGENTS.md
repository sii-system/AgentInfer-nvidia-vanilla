# 运行时组装

- [config.py](config.py)：读取 YAML、合并 checkpoint 描述、生成 IPC 地址。
- [topology.py](topology.py)：InstanceSpec 保存实例设备、配置和命令，RankContext 保存 rank 身份与通信组。
- [build.py](build.py)：默认 DP/TP 实例划分与组件组装，替换实现时从这里接入。
- [launcher.py](launcher.py)：启动共享 CPU workers 与实例命令，收齐实例 ready。
- [rank_worker.py](rank_worker.py)：RankWorker、VanillaDPTPRankWorker 和 rank 启动入口。
- [weight_cache.py](weight_cache.py)：device daemon 的 CLI，按部署配置预加载 GPU 权重。

实例划分、进程数、通信初始化与组装由后端决定。GPU 提交读 [engine](engine/AGENTS.md)，物理缓存读 [cache](cache/AGENTS.md)，新增实现读 [扩展指南](../../../docs/extending.md)。
