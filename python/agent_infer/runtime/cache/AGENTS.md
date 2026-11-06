# GPU 缓存存储

- [spec.py](spec.py)：CacheTensorSpec 定义 shape、dtype、对齐；CacheGroupSpec 定义组、token 粒度和保留策略。
- [pool.py](pool.py)：GmemPool 基类与 SeparateGmemPool；建立 Tensor view，并提供 Scheduler 创建入口。
- [general_gmempool.py](general_gmempool.py)：默认统一字节池，各组共享 block 额度。
- [__init__.py](__init__.py)：按配置选择 general 或 separate。

模型声明需求，池分配 GPU storage 并建立 offset / stride 视图；[C++ cache](../../../../cpp/cache/AGENTS.md) 管 block ID、引用和请求映射。

统一池的一个物理 block 同时只归一个组。padding 占物理容量，view 只显示有效元素；kernel 必须使用真实 stride，不能直接 flatten 带 padding 的缓存。

num_pages 在统一池中是整个池的 block 数。混合模型不能直接用 num_pages × page_size 推算可用上下文长度。具体布局和状态恢复边界见 [缓存说明](../../../../docs/cache.md)。

模型声明逻辑 block_tokens 与物理 Tensor shape；分片方式与两者的对应关系由具体后端定义。
