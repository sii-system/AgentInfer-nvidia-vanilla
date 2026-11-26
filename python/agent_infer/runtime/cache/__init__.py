import torch
import torch.distributed as dist

from .general_gmempool import generalGmempool
from .pool import GmemPool, SeparateGmemPool
from .spec import CacheGroupSpec, CacheTensorSpec, align


def build_pool(config, groups, *, tp_group=None):
    mode = config.get("cache_pool", "general")
    if mode == "general":
        if "cache_memory_mib" in config:
            return generalGmempool(groups, memory_bytes=int(config["cache_memory_mib"] * 1024 ** 2))
        if "num_pages" in config:
            return generalGmempool(groups, config["num_pages"])
        ratio = config["gpu_memory_utilization"]
        if not 0 < ratio <= 1:
            raise ValueError("gpu_memory_utilization 必须在 (0, 1] 内")
        # 先完成 TP 通信初始化，再从整卡预算扣除已有显存占用。
        if tp_group is not None:
            device = "cuda" if dist.get_backend(tp_group) == "nccl" else "cpu"
            device_ids = [torch.cuda.current_device()] if device == "cuda" else None
            dist.barrier(group=tp_group, device_ids=device_ids)
        free, total = torch.cuda.mem_get_info()
        budget = int(total * ratio) - (total - free)
        if tp_group is not None:
            rank_budget = torch.tensor(budget, dtype=torch.int64, device=device)
            dist.all_reduce(rank_budget, op=dist.ReduceOp.MIN, group=tp_group)
            budget = rank_budget.item()
        return generalGmempool(groups, memory_bytes=budget)
    assert mode == "separate", "cache_pool 必须为 general 或 separate"
    assert "cache_memory_mib" not in config, "独立分池通过 cache_group_blocks 显式分配容量"
    counts = config.get("cache_group_blocks")
    if counts is None:
        counts = {group.name: config["num_pages"] for group in groups}
    assert set(counts) == {group.name for group in groups}
    return SeparateGmemPool(groups, [counts[group.name] for group in groups])
