# 配置入口

- runtime.yaml：默认 Vanilla DP/TP 服务配置，tokenizer 指向独立下载的资产。
- model.yaml：Qwen3-0.6B 官方结构，默认随机权重；checkpoint_path 可指定真实权重。
- benchmark.yaml：客户端地址、请求数、并发和生成长度。

默认组件在 runtime/build.py 组装。pending_limit 控制在途结果深度，默认 2，设为 0 时立即退休。max_requests、max_batch_size、max_batch_tokens 与缓存容量按实例计算。

decode_cuda_graph 默认开启，为纯 decode 捕获 B1 到 max_batch_size 的图；设为 false 使用 eager。

[glm53.yaml](glm53.yaml) 是 GLM-5.3 的模型参数：MLA、DSA indexer、noaux_tc MoE 与 FP8 块量化字段，checkpoint 的 config.json 提供其余默认值。

解析见 [config.py](../python/agent_infer/runtime/config.py)，接入见 [扩展指南](../docs/extending.md)，运行命令见 [README](../README.md)。
