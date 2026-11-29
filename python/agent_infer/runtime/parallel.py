import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


_MERGE_TRITON_CONTEXT = None


@dataclass(frozen=True)
class DcpPartition:
    # 单段/PP段内的 DCP 与完整 TP 组重合，不另建 NCCL subgroup。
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
            raise ValueError("DCP 要求所在实例的完整 TP 组整体参与")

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

    def merge_attention(self, out, lse, valid_lengths=None):
        if valid_lengths is not None:
            # 不依赖 backend 对零长度行返回的 LSE：这类行必须贡献零权重。
            visible = valid_lengths.to(torch.int32).gt(0).unsqueeze(-1)
            out = torch.where(visible.unsqueeze(-1), out, torch.zeros_like(out))
            lse = torch.where(visible, lse, torch.full_like(lse, float("-inf")))
        if out.shape[:2] != lse.shape:
            raise ValueError(f"partial out {tuple(out.shape)} 与 LSE {tuple(lse.shape)} 不匹配")
        if out.dtype != torch.bfloat16 or out.shape[-1] % 2 or lse.dtype != torch.float32:
            raise TypeError("DCP merge 要求 BF16 even-dim out 与 FP32 LSE")
        if os.environ.get("GLM53_DCP_RS_MERGE") == "1":
            return self._merge_attention_rs(out, lse)
        return self._merge_attention_packed(out, lse)

    def _merge_attention_packed(self, out, lse):
        # 默认 packed 基线：两个 BF16/LSE bit pattern 一次 all-gather，再按
        # logsumexp 合并。显式保留给对照与没有 SGLang DCP 后端的环境。
        packed = torch.empty((*out.shape[:2], out.shape[-1] // 2 + 1),
                             dtype=torch.int32, device=out.device)
        packed[..., :-1] = out.contiguous().view(torch.int32)
        packed[..., -1] = lse.contiguous().view(torch.int32)
        gathered = torch.empty((self.size, *packed.shape), dtype=torch.int32,
                               device=out.device)
        dist.all_gather_into_tensor(gathered, packed, group=self.group)
        # 融合 kernel 的数值契约只在 2 的幂 size 上逐位验证过（生产拓扑是 DCP8/TP8，
        # 单实例是 1）；其它 size 继续走下面的 PyTorch 基线，不拿未验证的舍入上线。
        if (os.environ.get("GLM53_DCP_FUSED_MERGE", "1") == "1"
                and self.size & (self.size - 1) == 0):
            # 只给 kernel 全 rank 的 packed 缓冲：logsumexp/权重/顺序累加都在里面
            # 一次算完，不再每层付一串 PyTorch 小 kernel。
            from agent_infer.kernels.dcp_merge import merge_packed_v
            return merge_packed_v(gathered, self.rank, self.local_heads)
        lses = gathered[..., -1].contiguous().view(torch.float32)
        global_lse = torch.logsumexp(lses, dim=0)
        weights = torch.nan_to_num(
            torch.exp(lses - global_lse), nan=0.0, posinf=0.0, neginf=0.0)
        # 一次完成 [size, B, heads, dim] 的 BF16→FP32 转换，再按 rank 顺序做
        # 乘法与原地加法：保留原实现的 float32 舍入顺序，避免把归约改成树形后
        # 在 greedy 近 tie 上分叉。
        partial = gathered[..., :-1].view(torch.bfloat16).to(torch.float32)
        merged = partial[0] * weights[0].unsqueeze(-1)
        for rank in range(1, self.size):
            merged.add_(partial[rank] * weights[rank].unsqueeze(-1))
        begin = self.rank * self.local_heads
        return merged.to(out.dtype)[:, begin:begin + self.local_heads].contiguous()

    def _merge_attention_rs(self, out, lse):
        # SGLang cp_lse_ag_out_rs_mla：只 all-gather 很小的 LSE，用 Triton
        # 完成自然对数归一化，再沿 head reduce-scatter，而不是搬完整 out。
        from sglang.kernels.ops.attention.dcp_kernels import CPTritonContext, correct_attn_out

        global _MERGE_TRITON_CONTEXT
        if _MERGE_TRITON_CONTEXT is None:
            _MERGE_TRITON_CONTEXT = CPTritonContext()
        rows, heads, dim = out.shape
        assert heads == self.local_heads * self.size, "DCP merge 要求完整 head 空间"
        lses = torch.empty((self.size, *lse.shape), dtype=torch.float32,
                           device=out.device)
        dist.all_gather_into_tensor(lses, lse.contiguous(), group=self.group)
        # FlashMLA 在调用前已把 LSE 转成自然对数，不能与 exp2 混用。
        corrected, _ = correct_attn_out(
            out, lses, self.rank, _MERGE_TRITON_CONTEXT,
            out.new_empty((heads, rows, dim)), is_lse_base_on_e=True)
        assert corrected.is_contiguous(), "DCP Triton 输出必须保持 head-major contiguous"
        flat = corrected.reshape(self.size, -1)
        received = torch.empty_like(flat[0])
        dist.reduce_scatter_tensor(received, flat, group=self.group)
        return received.view(self.local_heads, rows, dim).transpose(0, 1).contiguous()
