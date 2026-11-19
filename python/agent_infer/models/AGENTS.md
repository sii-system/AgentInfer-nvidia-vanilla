# 模型与权重

这里接入目标模型结构、权重切片、打包布局和 forward。base 不要求统一模型基类。

[vanilla_model.py](vanilla_model.py) 提供 VanillaModel，采用 Qwen3-0.6B 结构，默认随机权重，也支持真实 checkpoint；实现 Dense 前向和 TP 切片。普通启动和 device daemon 预加载共用 load_weights，模型通过 bind_weights 装配最终 Tensor。

[checkpoint_loader.py](checkpoint_loader.py) 提供 safetensors 磁盘加载与 IPC 加载选择，形状校验和最终布局由模型决定。使用该工具需安装 gpu 可选依赖。

新增模型声明 CacheGroupSpec，由 Engine 绑定物理缓存和初始化状态。Window/State 的恢复需要专用策略，不能直接使用 Full 前缀命中。

接入步骤见 [扩展指南](../../../docs/extending.md)，算子见 [kernels](../kernels/AGENTS.md)，权重工具见 [权重缓存](../../../docs/weight_cache.md)。
