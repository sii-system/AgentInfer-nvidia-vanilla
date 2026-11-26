import argparse
from copy import copy
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.models.glm53_model import Glm53Model
from agent_infer.runtime.parallel import DcpPartition
from glm53_check import build_full_layer, reduced_full_config


def make_local_layer(full, local_moe, rank, world):
    # 真实 TP 中 attention 的 q_b/o/w_kc/w_vc 按 head 切分，而 kv_a、norm、indexer
    # 是复制权重；合成测试必须保持同一约定，否则各 rank 的 KV 不一致。
    c = reduced_full_config()
    heads = c["num_attention_heads"] // world
    qk_rope = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
    begin, end = rank * heads, (rank + 1) * heads
    layer = copy(local_moe)
    q_weight, q_scale = full.q_b
    layer.q_b = (q_weight[begin * qk_rope:end * qk_rope].contiguous(),
                 q_scale[begin * qk_rope // 128:end * qk_rope // 128].contiguous())
    o_weight, o_scale = full.o
    layer.o = (o_weight[:, begin * c["v_head_dim"]:end * c["v_head_dim"]].contiguous(),
               o_scale[:, begin * c["v_head_dim"] // 128:end * c["v_head_dim"] // 128].contiguous())
    layer.w_kc = full.w_kc[begin:end].contiguous()
    layer.w_vc = full.w_vc[begin:end].contiguous()
    for name in ("input_norm", "post_norm", "q_a", "q_a_norm", "kv_a", "kv_a_norm",
                 "index_wk", "index_weights_proj", "index_wq_b", "index_k_norm",
                 "index_k_norm_bias"):
        if hasattr(full, name):
            setattr(layer, name, getattr(full, name))
    return layer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=4)
    args = parser.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 4, "本检查验证目标 PP 段内的 TP4+DCP4"
    torch.cuda.set_device(rank)
    c = reduced_full_config()
    c["num_hidden_layers"] = args.layers
    c["indexer_types"] = c["indexer_types"][:args.layers]
    c["first_k_dense_replace"] = min(c["first_k_dense_replace"], args.layers)
    model = object.__new__(Glm53Model)
    model.config, model.rank, model.world = c, rank, world
    model.group, model.heads = dist.group.WORLD, c["num_attention_heads"] // world
    model.dcp = DcpPartition(4, rank, model.heads, dist.group.WORLD)
    model.local_vocab, model.vocab_start = c["vocab_size"] // world, rank * (c["vocab_size"] // world)
    model.embedding = torch.randn(c["vocab_size"], c["hidden_size"], device="cuda",
                                     dtype=torch.bfloat16) * 0.05
    model.lm_head = model.embedding
    model.final_norm = torch.randn(c["hidden_size"], device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    torch.manual_seed(511)
    full_layers = [build_full_layer(c, index, 1) for index in range(c["num_hidden_layers"])]
    local_moE = [build_full_layer(c, index, world) for index in range(c["num_hidden_layers"])]
    model.layers = [make_local_layer(full, local, rank, world)
                    for full, local in zip(full_layers, local_moE)]

    history, prompt_rows = 40, 32
    latent_dim = c["kv_lora_rank"] + c["qk_rope_head_dim"]
    full_count = sum(kind == "full" for kind in Glm53Model.layer_kinds(c))

    def caches():
        return (tuple(torch.zeros(history, latent_dim, device="cuda", dtype=torch.bfloat16)
                      for _ in range(c["num_hidden_layers"])),
                tuple(torch.zeros(history, c["index_head_dim"], device="cuda",
                                  dtype=torch.float8_e4m3fn) for _ in range(full_count)),
                tuple(torch.zeros(history, device="cuda", dtype=torch.float32)
                      for _ in range(full_count)))

    def ctx(ids, positions, sample_rows, dcp_decode):
        positions_t = torch.tensor(positions, device="cuda", dtype=torch.int64)
        return SimpleNamespace(
            positions=positions_t, write_rows=positions_t.clone(),
            pack_slots=torch.arange(history, device="cuda", dtype=torch.int32),
            ks=torch.zeros(len(ids), device="cuda", dtype=torch.int32),
            ke=(positions_t + 1).to(torch.int32),
            sample_rows=torch.tensor(sample_rows, device="cuda", dtype=torch.int64),
            plan=SimpleNamespace(sample_rows=sample_rows), dcp_decode=dcp_decode)

    prompt_ids = torch.arange(prompt_rows, device="cuda", dtype=torch.int64)
    pre_ctx = ctx(prompt_ids.tolist(), list(range(prompt_rows)), [prompt_rows - 1], False)
    latent, index_k, index_scale = caches()
    with torch.inference_mode():
        model.forward(prompt_ids, pre_ctx, latent, index_k, index_scale)
    # 先直接对照同一层 decode 的 MLA 输出，排除 top-k 调度对判断的干扰。
    layer = model.layers[0]
    token_1 = torch.tensor([prompt_rows], device="cuda", dtype=torch.int64)
    h = model.norm(model.embed(token_1), layer.input_norm)
    q_lora = model.q_lora_of(layer, h)
    slots_1 = torch.arange(prompt_rows + 1, device="cuda", dtype=torch.int32).unsqueeze(0)
    len_1 = torch.full((1,), prompt_rows + 1, device="cuda", dtype=torch.int32)
    with torch.inference_mode():
        mla_local = model.mla(layer, h, q_lora, torch.tensor([prompt_rows], device="cuda", dtype=torch.int64),
                              latent[0], torch.tensor([prompt_rows], device="cuda", dtype=torch.int64),
                              slots_1, len_1, return_pre_proj=True)
        mla_dcp = model.mla(layer, h, q_lora, torch.tensor([prompt_rows], device="cuda", dtype=torch.int64),
                            latent[0], torch.tensor([prompt_rows], device="cuda", dtype=torch.int64),
                            slots_1, len_1, return_pre_proj=True, dcp_decode=True)
    local_head = model.heads
    ref_head = mla_local[:, 0:local_head]
    rel_mla = ((ref_head.float() - mla_dcp.float()).abs().max()
               / ref_head.float().abs().max()).item()
    if rank == 0:
        print(f"单层 MLA DCP4 对照: {rel_mla:.4e}", flush=True)
    assert rel_mla < 5e-2, f"单层 MLA DCP4 不一致: {rel_mla:.4e}"

    # 从同一个 prefill 状态分别走“完整TP4”和“DCP4”的单token decode。
    saved = (tuple(t.clone() for t in latent), tuple(t.clone() for t in index_k),
             tuple(t.clone() for t in index_scale))
    token = torch.tensor([prompt_rows], device="cuda", dtype=torch.int64)
    src = c["vocab_size"] // 2
    decode_ctx = ctx([0], [prompt_rows], [0], False)
    with torch.inference_mode():
        expected = model.forward(token, decode_ctx, latent, index_k, index_scale)
    latent, index_k, index_scale = saved
    dcp_ctx = ctx([0], [prompt_rows], [0], True)
    with torch.inference_mode():
        got = model.forward(token, dcp_ctx, latent, index_k, index_scale)
    torch.cuda.synchronize()
    rel = ((expected.float() - got.float()).abs().max() / expected.float().abs().max()).item()
    if rank == 0:
        print(f"TP4+DCP4 单token decode logits相对误差: {rel:.4e}", flush=True)
    # 单层 MLA 的差异只有 3.9e-3；经残差和LM head放大后，bf16归约的logit最大
    # 相对差可以到几个百分点，因此最终判据必须是采样结果，不是logit位级相等。
    assert int(expected.argmax(-1)[0]) == int(got.argmax(-1)[0]), "DCP4 改变了 argmax"
    assert rel < 1.5e-1, f"DCP4 logits 偏差超出bf16归约范围: {rel:.4e}"
    if rank == 0:
        print("TP4+DCP4 模型decode: OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
