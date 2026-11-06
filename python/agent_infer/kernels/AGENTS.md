# 通用 GPU 工具

- [norm.py](norm.py)：FlashInfer RMSNorm 接口。
- [sampling.py](sampling.py)：逐请求 greedy、temperature、top-k、top-p 采样。
- [metadata.py](metadata.py)：打包整数 metadata 后上传并散写固定 GPU buffer。

使用这些工具需安装 gpu 可选依赖。调用方选择设备和 CUDA stream，并保活 upload_metadata 返回的 host 与 payload，直到传输和消费完成。

目标模型按需接入成熟算子库或实现融合，维护真实 stride、数值边界和许可证。新增依赖记录在 pyproject.toml 与 [第三方说明](../../../third_party/README.md)。
