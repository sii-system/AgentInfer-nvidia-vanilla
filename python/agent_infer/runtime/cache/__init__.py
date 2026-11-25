from .general_gmempool import generalGmempool
from .pool import GmemPool, SeparateGmemPool, TokenMajorGmemPool
from .spec import CacheGroupSpec, CacheTensorSpec, align


def build_pool(config, groups):
    mode = config.get("cache_pool", "general")
    if mode == "general":
        pool = generalGmempool(groups, config["num_pages"])
        if "cache_memory_mib" in config:
            pool = generalGmempool(groups, int(config["cache_memory_mib"] * 1024 ** 2) // pool.block_bytes)
        return pool
    if mode == "token_major":
        # 每张量独占连续存储；容量按 group 名显式给出块数。
        assert "cache_memory_mib" not in config, "token_major 池通过 cache_group_blocks 显式分配容量"
        counts = config["cache_group_blocks"]
        assert set(counts) == {group.name for group in groups}, "cache_group_blocks 必须覆盖全部缓存组"
        return TokenMajorGmemPool(groups, [counts[group.name] for group in groups])
    assert mode == "separate", "cache_pool 必须为 general、separate 或 token_major"
    assert "cache_memory_mib" not in config, "独立分池通过 cache_group_blocks 显式分配容量"
    counts = config.get("cache_group_blocks", {group.name: config["num_pages"] for group in groups})
    assert set(counts) == {group.name for group in groups}
    return SeparateGmemPool(groups, [counts[group.name] for group in groups])
