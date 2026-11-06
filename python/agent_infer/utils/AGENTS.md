# 通用工具

这里放可独立使用的工具。当前只有 [weight_cache](weight_cache/AGENTS.md)：daemon 常驻 CPU 权重，通过 CUDA IPC 上传到调用方分配的 GPU Tensor。

工具不导入模型或 runtime。模型如何选择工具由 [checkpoint_loader.py](../models/checkpoint_loader.py) 决定，权重切片与布局仍属于模型。
