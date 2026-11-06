# 缓存 ID 与生命周期

- [block_pool.h](block_pool.h)、[block_pool.cpp](block_pool.cpp)：管理物理 block ID、组归属和引用计数。
- [cache_group.h](cache_group.h)：CacheGroup，以及 Full / Window / State 的分配和保留规则。
- [cache_manager.h](cache_manager.h)、[cache_manager.cpp](cache_manager.cpp)：协调多组预留、前缀、淘汰与回收。
- [radix_tree.h](radix_tree.h)、[radix_tree.cpp](radix_tree.cpp)：整页前缀匹配、多页压缩节点和批量 LRU 淘汰。

这里只管理 ID 和映射，不分配 GPU Tensor。默认各组共享 BlockPool，也支持独立分池；引用归零后 block 才能跨组重用。

活动请求和树分别持有引用。前缀只命中完整页，最后一个 prompt token 仍需执行以产生 logits。最终退休时插树，普通 decode 不插树。

evict 按缺口批量回收，可能整段多释放；活动引用保护的页不能淘汰。Window 移出的页也要等在途计划退休才能重用。

State / Window 的模型专用 checkpoint 恢复不在这里自动完成；没有恢复策略时从头执行。物理布局看 [Python cache](../../python/agent_infer/runtime/cache/AGENTS.md)，完整边界看 [缓存说明](../../docs/cache.md)。构建目标为 infer_cache。
