"""DCP fused packed merge 与原 PyTorch 顺序乘加的 bitwise 对照。

不需要模型权重或 NCCL；单卡即可。LSE/weights 仍由 PyTorch 产生，分别检查
FP32 顺序累加和 BF16 输出。额外覆盖全 -inf LSE 的零贡献行与不同 rank/rows。
"""

import torch

from agent_infer.kernels.dcp_merge import merge_packed_v


def check(size: int, rows: int, rank: int) -> None:
    torch.manual_seed(20261106 + size * 100 + rows + rank)
    heads, dim, local_heads = 64, 512, 8
    out = (torch.rand((size, rows, heads, dim), device="cuda") * 2 - 1).to(torch.bfloat16)
    lses = torch.randn((size, rows, heads), device="cuda") * 4
    if rows > 1:
        out[:, 1] = 0
        lses[:, 1] = float("-inf")
    packed = torch.empty((size, rows, heads, dim // 2 + 1), dtype=torch.int32,
                         device="cuda")
    packed[..., :-1] = out.contiguous().view(torch.int32)
    packed[..., -1] = lses.contiguous().view(torch.int32)
    lse2 = packed[..., -1].contiguous().view(torch.float32)
    global_lse = torch.logsumexp(lse2, dim=0)
    weights = torch.nan_to_num(
        torch.exp(lse2 - global_lse), nan=0.0, posinf=0.0, neginf=0.0)
    partial = packed[..., :-1].view(torch.bfloat16).to(torch.float32)
    expected_fp32 = partial[0] * weights[0].unsqueeze(-1)
    for r in range(1, size):
        expected_fp32.add_(partial[r] * weights[r].unsqueeze(-1))
    begin = rank * local_heads
    expected_fp32 = expected_fp32[:, begin:begin + local_heads].contiguous()
    expected = expected_fp32.to(torch.bfloat16).contiguous()
    actual_fp32 = merge_packed_v(
        packed[..., :-1].view(torch.bfloat16), weights, rank, local_heads,
        cast_bf16=False)
    assert torch.equal(actual_fp32, expected_fp32), (
        f"FP32 顺序乘加不一致: size={size}, rows={rows}, rank={rank}")
    actual = merge_packed_v(
        packed[..., :-1].view(torch.bfloat16), weights, rank, local_heads)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual, expected), (
        f"BF16 输出不一致: size={size}, rows={rows}, rank={rank}")


def main() -> None:
    for size in (1, 2, 4, 8):
        for rank in (0, size - 1):
            check(size, 8, rank)
    for rows in (1, 16):
        for rank in (0, 7):
            check(8, rows, rank)
    print("DCP fused packed merge FP32/BF16 bitwise: OK")


if __name__ == "__main__":
    main()
