# 通用 GPU 工具

- [norm.py](norm.py)：FlashInfer RMSNorm 接口。
- [sampling.py](sampling.py)：逐请求 greedy、temperature、top-k、top-p 采样。
- [speculative_sampling.py](speculative_sampling.py)、[trace_replay.py](trace_replay.py)：单链验证采样、验证输入打包与回放结果暂存。
- [metadata.py](metadata.py)：打包整数 metadata 后上传并散写固定 GPU buffer。

使用这些工具需安装 gpu 可选依赖。调用方选择设备和 CUDA stream，并保活 upload_metadata 返回的 host 与 payload，直到传输和消费完成。

[fp8_blockwise.py](fp8_blockwise.py) 封装 128×128 块量化的线性层：激活按 token 分组量化得到 `[M, K/128]` scale，权重用 checkpoint 自带的 `[N/128, K/128]` 块 scale，GEMM 走 deep_gemm 的 `recipe=(1,128,128)`；同时提供块反量化供无法走 GEMM 的权重重排使用。

目标模型按需接入成熟算子库或实现融合，维护真实 stride、数值边界和许可证。新增依赖记录在 pyproject.toml 与 [第三方说明](../../../third_party/README.md)。
