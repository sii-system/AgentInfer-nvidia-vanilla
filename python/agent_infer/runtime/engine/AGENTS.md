# GPU 执行

[base.py](base.py) 定义 Engine 接口：forward、wait_result、close。具体实现负责模型、Tensor、物理缓存、GPU metadata、通信及完成等待；sample、CUDA stream 和 Graph 策略按目标实现。

[vanilla_engine.py](vanilla_engine.py) 提供 VanillaEngine：单 CUDA 流提交、pinned metadata、forward/sample 分离与逐轮事件等待；默认使用 VanillaModel，模型计算与缓存绑定可派生替换。

[trace_replay.py](trace_replay.py) 负责轨迹读取与请求槽上传。TraceReplayEngine 保留原采样，再以 GPU 轨迹 token 提交结果。

[decode_graph.py](decode_graph.py) 为每个实际 decode batch size 捕获固定输入与页表的模型前向，默认开启；metadata/planning、sample 和 D2H 在图外，prefill 与混合批次使用 eager。关闭通信组前先释放图。

异步源缓冲、结果和完成事件由逐轮上下文保活，完成后才能退休计划与释放缓存。关闭时先结束 GPU 工作，再销毁通信资源。

使用 device cache 时 Engine 持有权重租约。关闭顺序为等待推理流、销毁 CUDA Graph、释放模型 Tensor、关闭 IPC 映射并归还租约。

[glm53_engine.py](glm53_engine.py) 提供 Glm53Engine：绑定 latent 与 index-K 的按槽位二维视图，把稀疏索引从历史位置回映到物理槽位，并在模型前向之外负责采样提交与逐轮事件；TP8 单段提供受控 decode CUDA graph，需显式 quota 且 pending_limit=1；PP 段和轨迹重放不支持。

PP2+TP4+DCP4 还提供受控的单步 MTP/top-k=1：`speculative_width=2` 时每轮验证相邻两行，按实际接受数退休并回滚拒绝行。草稿输入与主 token 分开保存，PP 尾段把下一轮草稿回传给头段所有 rank。当前只支持显式 `GLM53_FLASHMLA=0` 的 eager 路径；原有 TP8 decode graph 不能直接用于 MTP。

组件接入见 [扩展指南](../../../../docs/extending.md)，CPU 与 GPU 的边界见 [运行时说明](../../../../docs/runtime.md)。
