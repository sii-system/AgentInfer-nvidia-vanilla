# Device 权重缓存

[server.py](server.py) 用调用方传入的加载函数预加载每张卡的权重。每张卡使用一块独立 CUDA allocation，预加载完成后启动 socket。

[client.py](client.py) 检查部署身份、物理 GPU UUID 和分片，通过 CUDA IPC 导入一组具名 Tensor。模型只读使用这些 Tensor。释放前先完成 GPU 工作、销毁 CUDA Graph 和 Tensor 视图。

Device daemon 通过 pidfd 确认异常退出的 rank。当前部署的权重由 device daemon 持有，全部 rank 退出后仍保留。

CLI 和模型接入见 [权重缓存说明](../../../../../docs/weight_cache.md)。
