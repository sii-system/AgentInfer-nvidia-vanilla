import argparse
from copy import copy
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model
from agent_infer.runtime.parallel import DcpPartition
from glm53_check import reduced_full_config, build_mla_layer


def slice_attention(full, rank, world):
    # 从同一个完整层取各TP rank的权重，避免与单段参考比较时使用不同合成权重。
    c = reduced_full_config()
    heads = c["num_attention_heads"]
    local_heads = heads // world
    begin, end = rank * local_heads, (rank + 1) * local_heads
    layer = copy(full)
    for name in ("q_b",):
        weight, scale = getattr(full, name)
        first, last = begin * c["qk_head_dim"], end * c["qk_head_dim"]
        assert first % 128 == 0 and last % 128 == 0
        setattr(layer, name, (weight[first:last].contiguous(),
                              scale[first // 128:last // 128].contiguous()))
    weight, scale = full.o
    first, last = begin * c["v_head_dim"], end * c["v_head_dim"]
    layer.o = (weight[:, first:last].contiguous(),
               scale[:, first // 128:last // 128].contiguous())
    layer.w_kc = full.w_kc[begin:end].contiguous()
    layer.w_vc = full.w_vc[begin:end].contiguous()
    return layer


def main():
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4, "本校验运行的是目标PP段内 TP4+DCP4"
    torch.cuda.set_device(rank)
    c = reduced_full_config()
    torch.manual_seed(419)
    full_layer = build_mla_layer(c, 1)
    layer = slice_attention(full_layer, rank, world)

    dcp = DcpPartition(size=4, rank=rank, local_heads=16, group=dist.group.WORLD)
    model = object.__new__(Glm53Model)
    model.config, model.rank, model.world = c, rank, world
    model.group, model.dcp, model.heads = dist.group.WORLD, dcp, 16
    template = object.__new__(Glm53Model)
    template.config, template.rank, template.world = c, 0, 1
    template.group, template.dcp, template.heads = None, None, 64

    rows, history, count = 2, 96, 73
    x_norm = torch.randn(rows, c["hidden_size"], device="cuda", dtype=torch.bfloat16) * 0.05
    q_lora = torch.randn(rows, c["q_lora_rank"], device="cuda", dtype=torch.bfloat16) * 0.05
    positions = torch.arange(history - rows, history, device="cuda", dtype=torch.int64)
    latent = torch.randn(history, c["kv_lora_rank"] + c["qk_rope_head_dim"],
                          device="cuda", dtype=torch.bfloat16) * 0.1
    slots = torch.arange(history, device="cuda", dtype=torch.int32).unsqueeze(0).expand(rows, -1).contiguous()
    slots[:, count:] = -1
    lengths = torch.full((rows,), count, device="cuda", dtype=torch.int32)
    expected = template.mla(full_layer, x_norm, q_lora, positions, latent, positions,
                             slots, lengths, return_pre_proj=True)
    got = model.mla(layer, x_norm, q_lora, positions, latent, positions,
                    slots, lengths, return_pre_proj=True, dcp_decode=True)
    assert got.shape == (rows, 16, c["kv_lora_rank"]), tuple(got.shape)
    reference = expected[:, rank * 16:(rank + 1) * 16]
    torch.cuda.synchronize()
    rel = ((reference.float() - got.float()).abs().max() / reference.float().abs().max()).item()
    if rank == 0:
        print(f"TP4+DCP4 q聚合/KV ownership/LSE合并: rel={rel:.4e}", flush=True)
    assert rel < 0.05, f"DCP4与相同权重的整体计算不一致: {rel:.4e}"

    # 全部rank调用顺序一致，直到collective完成才结束；不需要额外堵塞GPU资源。
    dist.barrier()
    if rank == 0:
        print("目标PP段内 TP4+DCP4: OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
