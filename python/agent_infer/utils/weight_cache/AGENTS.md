# 权重缓存工具

- [host_weight_cache](host_weight_cache/AGENTS.md)：host daemon 缓存 RAM 原始权重，上传到 rank 分配的 GPU Tensor。
- [device_weight_cache](device_weight_cache/AGENTS.md)：device daemon 持有 HBM 权重，rank 通过 CUDA IPC 直接映射。
- [cuda_ipc.py](cuda_ipc.py) 与 [weight_cache_rpc.py](weight_cache_rpc.py)：两种缓存共用的 CUDA 句柄和 Unix socket 消息工具。

工具不导入模型或 runtime。权重切片和布局由模型定义，device daemon 的预加载入口由 runtime 组装。
