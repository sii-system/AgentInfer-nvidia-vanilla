# 缓存分组与物理池

模型以 CacheGroupSpec 声明连续 group ID、名称、block_tokens、资源 shape/dtype/对齐和保留策略。同组资源共享逻辑映射，物理区域按 placements 打包。

GmemPool 创建 GPU storage 与 Tensor view。generalGmempool 使用统一字节池，block 大小按各组最大需求和共同对齐计算，各组共享 block 额度，一个活动 block 只归一个组。SeparateGmemPool 按组分配独立 storage 和容量。view 的 stride 包含 padding，算子必须按实际 stride 寻址。

cache_pool 为 general 或 separate。num_pages 表示统一池总 block 数；cache_memory_mib 可按每个池的字节预算反推容量。独立分池用 cache_group_blocks 按组名称指定容量。逻辑 token 粒度由 CacheGroupSpec.block_tokens 决定，不能将多组总容量直接换算为 num_pages × 页长。

默认 Vanilla 统一池使用 `gpu_memory_utilization: 0.9`。启动时加载权重并分配 attention workspace 后，从整卡目标显存中扣除当前已用显存，剩余预算向下取整成页。TP 使用各 rank 中最小的预算。CUDA Graph 和推理临时分配还会使用显存，所以该比例是分配时的目标。显式指定 `cache_memory_mib` 或 `num_pages` 时优先使用显式容量。

C++ BlockPool 管理 ID、组归属与引用计数。FullCacheGroup 保存历史，WindowCacheGroup 保留所需窗口，StateCacheGroup 为序列保留当前状态。CacheManager 协调联合预留、前缀匹配与回收。Full 前缀按各组共同 token 边界匹配，最终退休才插入完整页；滑窗移出页由在途 GroupCachePlan 保护。

Window/State 的 GPU 初始化、更新与 checkpoint 恢复属于后端。没有专用恢复策略时从头计算，不使用 Full 组命中代替混合状态恢复。

BatchPlan.cache_groups 提供 writes、indptr、indices、last_page_len、first_blocks、initialized。Engine 将其转换为 GPU 参数，保活异步缓冲，完成后再允许退休与 block 复用。使用 CUDA Graph 时由后端保证被捕获地址的生命周期。

新增布局可继承 GmemPool；新增逻辑保留规则可继承 C++ CacheGroup，并补齐绑定。通用测试在 tests/cpp/test_cache.cpp，扩展入口见 [extending.md](extending.md)。
