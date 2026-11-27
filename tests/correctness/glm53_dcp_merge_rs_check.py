import os
from datetime import timedelta

import torch
import torch.distributed as dist

from agent_infer.runtime import parallel
from agent_infer.runtime.parallel import DcpPartition


def main():
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    assert world in (4, 8), f"测试覆盖 DCP4/DCP8，实际 world={world}"
    rows, heads, dim = 8, 64, 512
    lengths = torch.tensor([0, int(rank == 3), 2 if rank % 2 == 0 else 0,
                            2 if rank % 2 == 1 else 0, 2 if rank in (0, 7) else 0,
                            rank, int(rank < 4), 1], device="cuda", dtype=torch.int32)
    generator = torch.Generator(device="cuda").manual_seed(1106 + world)
    out = (torch.randn(rows, heads, dim, device="cuda", generator=generator,
                       dtype=torch.float32) * 0.2).to(torch.bfloat16)
    lse = torch.randn(rows, heads, device="cuda", generator=generator,
                      dtype=torch.float32) * 0.2 + 5.0
    out = out * (rank + 1)
    lse = lse + rank * 0.01
    partition = DcpPartition(world, rank, heads // world, dist.group.WORLD)
    with torch.inference_mode():
        # 直接固定旧基线，因此环境打开新路径时仍是比较两个算法，而非自比。
        # 基线手工做同样的 zero-length 预处理；实际调用走公开环境开关。
        visible = lengths.gt(0).unsqueeze(-1)
        base_out = torch.where(visible.unsqueeze(-1), out, torch.zeros_like(out))
        base_lse = torch.where(visible, lse, torch.full_like(lse, float("-inf")))
        expected = partition._merge_attention_packed(base_out, base_lse)
        os.environ["GLM53_DCP_RS_MERGE"] = "1"
        actual = partition.merge_attention(out, lse, lengths)
    assert parallel._MERGE_TRITON_CONTEXT is not None, "未调用 SGLang Triton 后端"
    assert parallel._MERGE_TRITON_CONTEXT.inner_kernel is not None, "Triton kernel 未启动"
    assert torch.isfinite(actual).all(), "reduce-scatter 输出包含非有限值"
    assert torch.equal(actual[0], torch.zeros_like(actual[0])), "全空 owned 行没有归零"
    relative = ((expected.float() - actual.float()).abs().max() /
                expected.float().abs().max()).item()
    assert relative < 5e-2, f"旧 packed 与新 reduce-scatter 对齐失败: {relative:.4e}"
    if rank == 0:
        print(f"DCP{world} Triton+reduce-scatter merge 对照: {relative:.4e}; OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank),
                            timeout=timedelta(seconds=90))
    main()
