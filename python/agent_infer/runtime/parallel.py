from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DcpPartition:
    # 目标拓扑中 DCP 就是所在 PP 段的完整 TP 组，不另建 NCCL subgroup。
    size: int
    rank: int
    local_heads: int
    group: object

    def __post_init__(self):
        if self.size <= 1:
            raise ValueError(f"DCP 分片数必须大于 1，实际 {self.size}")
        if self.local_heads <= 0:
            raise ValueError(f"local_heads 必须为正数，实际 {self.local_heads}")
        if dist.get_world_size(self.group) != self.size:
            raise ValueError("目标 PP2+TP4+DCP4 要求每个 TP 组整体参与 DCP")

    def local_public_kv(self, slot_indices):
        # 当前缓存索引指的仍是公开槽位，按 token 交错规则过滤本 rank 的部分。
        # slot_indices 可含 -1 padding，必须先排除，否则负数的模会误归到最后一个 rank。
        owned = (slot_indices >= 0) & (slot_indices % self.size == self.rank)
        order = torch.argsort(~owned, dim=1, stable=True)
        local = torch.gather(
            torch.where(owned, slot_indices, torch.full_like(slot_indices, -1)), 1, order)
        return local.contiguous(), owned.sum(dim=1).to(torch.int32)

    def gather_q(self, tensor):
        # TP 中是 head 切分。先沿 head 维聚合，之后的 KV ownership 与 head ownership
        # 才相互独立，可以被 sparse MLA 的 data-parallel heads 正确利用。
        received = [torch.empty_like(tensor) for _ in range(self.size)]
        dist.all_gather(received, tensor.contiguous(), group=self.group)
        return torch.cat(received, dim=1)

    def merge_attention(self, out, lse):
        # FlashInfer 这里返回自然对数 LSE，直接用 logsumexp/exp，不再做 log2 换算。
        if out.shape[:2] != lse.shape:
            raise ValueError(f"partial out {tuple(out.shape)} 与 LSE {tuple(lse.shape)} 不匹配")
        gathered_out = [torch.empty_like(out) for _ in range(self.size)]
        gathered_lse = [torch.empty_like(lse) for _ in range(self.size)]
        dist.all_gather(gathered_out, out.contiguous(), group=self.group)
        dist.all_gather(gathered_lse, lse.contiguous(), group=self.group)
        lses = torch.stack(gathered_lse).to(torch.float32)
        global_lse = torch.logsumexp(lses, dim=0)
        weights = torch.nan_to_num(
            torch.exp(lses - global_lse), nan=0.0, posinf=0.0, neginf=0.0)
        merged = sum(
            part.to(torch.float32) * weight.unsqueeze(-1)
            for part, weight in zip(gathered_out, weights)
        ).to(out.dtype)
        begin = self.rank * self.local_heads
        return merged[:, begin:begin + self.local_heads].contiguous()
