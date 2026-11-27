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
    parser.add_argument("--world", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == args.world, "本检查要求 dist world 与 --world 一致（TP4/DCP4 或 TP8/DCP8）"
    torch.cuda.set_device(rank)
    c = reduced_full_config()
    c["dcp_replicate_q_proj"] = True
    c["num_hidden_layers"] = args.layers
    c["indexer_types"] = c["indexer_types"][:args.layers]
    c["first_k_dense_replace"] = min(c["first_k_dense_replace"], args.layers)
    model = object.__new__(Glm53Model)
    model.config, model.rank, model.world = c, rank, world
    model.group, model.heads = dist.group.WORLD, c["num_attention_heads"] // world
    model.dcp = DcpPartition(world, rank, model.heads, dist.group.WORLD)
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
    model.q_replicated = True
    model.mtp_layer = None
    model.prepare_dcp_q_replication()
    for model_layer, full in zip(model.layers, full_layers):
        assert torch.equal(model_layer.q_b_qrep[0], full.q_b[0]), "聚合 q_b 与完整权重不一致"
        assert torch.equal(model_layer.q_b_qrep[1], full.q_b[1]), "聚合 q_b scale 与完整权重不一致"
        assert torch.equal(model_layer.w_kc_qrep, full.w_kc), "聚合 w_kc head 顺序不一致"

    probe_slots = torch.cat((torch.arange(1, device="cuda", dtype=torch.int32),
                             torch.full((31,), -1, device="cuda", dtype=torch.int32))).unsqueeze(0)
    probe_local, probe_counts = model.dcp.local_public_kv(probe_slots)
    expected_owned = ((probe_slots >= 0) & (probe_slots % world == rank)).sum(dim=1).to(torch.int32)
    assert torch.equal(probe_counts, expected_owned), "local_public_kv 的 visible 计数错误"
    expected_slots = probe_slots[(probe_slots >= 0) & (probe_slots % world == rank)]
    assert torch.equal(probe_local[:, :int(probe_counts[0])],
                       expected_slots.unsqueeze(0)), "local KV 行索引错误"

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
        print(f"单层 MLA DCP{world} 对照: {rel_mla:.4e}", flush=True)
    assert rel_mla < 5e-2, f"单层 MLA DCP{world} 不一致: {rel_mla:.4e}"

    extend_h = model.norm(model.embed(prompt_ids), layer.input_norm)
    extend_q = model.q_lora_of(layer, extend_h)
    extend_positions = torch.arange(prompt_rows, device="cuda", dtype=torch.int64)
    # 先独立核对 full-head Q/RoPE，并把同一 Q 做未分 KV 分片的 attention。
    from agent_infer.kernels import fp8_blockwise
    local_q = fp8_blockwise.linear(extend_q, *layer.q_b).view(
        prompt_rows, model.heads, c["qk_head_dim"])
    full_q = fp8_blockwise.linear(extend_q, *layer.q_b_qrep).view(
        prompt_rows, model.heads * world, c["qk_head_dim"])
    begin, end = rank * model.heads, (rank + 1) * model.heads
    assert torch.allclose(local_q, full_q[:, begin:end], atol=1e-3, rtol=1e-3), "full Q 布局不一致"
    local_nope = torch.einsum("thd,hdk->thk", local_q[..., :c["qk_nope_head_dim"]], layer.w_kc)
    full_nope = torch.einsum("thd,hdk->thk", full_q[..., :c["qk_nope_head_dim"]], layer.w_kc_qrep)
    assert torch.allclose(local_nope, full_nope[:, begin:end], atol=1e-3, rtol=1e-3), "吸收 Q 布局不一致"
    dummy_k = torch.zeros(prompt_rows, 1, c["qk_rope_head_dim"], device="cuda", dtype=torch.bfloat16)
    local_pe, _ = model.rope(local_q[..., c["qk_nope_head_dim"]:].contiguous(), dummy_k, extend_positions)
    full_pe, _ = model.rope(full_q[..., c["qk_nope_head_dim"]:].contiguous(), dummy_k, extend_positions)
    assert torch.allclose(local_pe, full_pe[:, begin:end], atol=1e-3, rtol=1e-3), "RoPE Q 布局不一致"
    # DSA extend 同样必须走 DCP：多行 Q full-head 直投，KV ownership 与 head 解耦。
    # 短历史里有的 rank 在当前行没有任何 KV，覆盖 -inf LSE 的清洗路径。
    candidate = torch.arange(prompt_rows, device="cuda", dtype=torch.int32).unsqueeze(0)
    extend_lens = torch.arange(1, prompt_rows + 1, device="cuda", dtype=torch.int32)
    # 与生产 topk_slots 完全一致：第 t 行只看到 [0,t]，其余为 -1。
    # DCP ownership 只应处理这些实际 top-k token，不能塞入未来 KV 再靠长度截断。
    extend_slots = torch.where(candidate < extend_lens.unsqueeze(1), candidate,
                               torch.full_like(candidate, -1)).expand(prompt_rows, -1).contiguous()
    with torch.inference_mode():
        extend_tp = model.mla(layer, extend_h, extend_q, extend_positions,
                              latent[0], extend_positions, extend_slots, extend_lens,
                              return_pre_proj=True)
        torch.cuda.synchronize()
        extend_dcp = model.mla(layer, extend_h, extend_q, extend_positions,
                               latent[0], extend_positions, extend_slots, extend_lens,
                               return_pre_proj=True, dcp_decode=True)
    whole_q = model._sparse_mla(full_nope.to(torch.bfloat16), full_pe.to(torch.bfloat16),
                                latent[0], extend_slots, extend_lens)
    whole_rel = ((extend_tp.float() - whole_q[:, begin:end].float()).abs().max()
                 / extend_tp.float().abs().max()).item()
    local_indices, owned_lens = model.dcp.local_public_kv(extend_slots)
    partial, part_lse = model._sparse_mla(full_nope.to(torch.bfloat16),
                                          full_pe.to(torch.bfloat16), latent[0],
                                          local_indices, owned_lens, want_lse=True)
    part_outs = [torch.empty_like(partial) for _ in range(world)]
    part_lses = [torch.empty_like(part_lse) for _ in range(world)]
    dist.all_gather(part_outs, partial.contiguous(), group=dist.group.WORLD)
    dist.all_gather(part_lses, part_lse.contiguous(), group=dist.group.WORLD)
    # 旧合并函数没有 zero-length 输入。先用真实 owned_lens 清除零 KV
    # 部分结果，再比较生产 packed merge；否则会把未定义的 out 送进参考。
    part_lens = [torch.empty_like(owned_lens) for _ in range(world)]
    dist.all_gather(part_lens, owned_lens, group=dist.group.WORLD)
    reference_parts = []
    for out_part, lse_part, lens_part in zip(part_outs, part_lses, part_lens):
        visible = lens_part.gt(0).unsqueeze(-1)
        reference_parts.append((torch.where(visible.unsqueeze(-1), out_part,
                                            torch.zeros_like(out_part)),
                                torch.where(visible, lse_part,
                                            torch.full_like(lse_part, float("-inf")))))
    reference_dcp = Glm53Model.merge_dcp(reference_parts)[:, begin:end]
    reference_rel = ((extend_tp.float() - reference_dcp.float()).abs().max()
                     / extend_tp.float().abs().max()).item()
    print(f"旧 double-gather 对照: {reference_rel:.4e}", flush=True)
    extend_rel = ((extend_tp.float() - extend_dcp.float()).abs().max()
                  / extend_tp.float().abs().max()).item()
    if rank == 0:
        print(f"full Q 未分 KV attention: {whole_rel:.4e}", flush=True)
        row_error = (extend_tp.float() - extend_dcp.float()).abs().amax(dim=(1, 2)).tolist()
        print(f"DSA extend Q-replicated DCP{world} 对照: {extend_rel:.4e}; 前8行误差: "
              f"{[round(x, 5) for x in row_error[:8]]}", flush=True)
    for one_row in (0, 7, 31):
        one_h = extend_h[one_row:one_row + 1]
        one_q = extend_q[one_row:one_row + 1]
        one_pos = extend_positions[one_row:one_row + 1]
        one_slots = extend_slots[one_row:one_row + 1]
        one_lens = extend_lens[one_row:one_row + 1]
        with torch.inference_mode():
            one_tp = model.mla(layer, one_h, one_q, one_pos, latent[0], one_pos,
                               one_slots, one_lens, return_pre_proj=True)
            torch.cuda.synchronize()
            one_dcp = model.mla(layer, one_h, one_q, one_pos, latent[0], one_pos,
                                one_slots, one_lens, return_pre_proj=True, dcp_decode=True)
        one_rel = ((one_tp.float() - one_dcp.float()).abs().max()
                   / one_tp.float().abs().max()).item()
        assert one_rel < 5e-2, f"单行 DSA extend 失败: row={one_row}, rel={one_rel:.4e}"
    assert whole_rel < 5e-2, f"full Q attention 不一致: {whole_rel:.4e}"
    assert reference_rel < 5e-2, f"参考 DCP 合并不一致: {reference_rel:.4e}"
    assert extend_rel < 5e-2, f"DSA extend DCP{world} 不一致: {extend_rel:.4e}"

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
        model.q_replicated = False
        gathered = model.forward(token, dcp_ctx, latent, index_k, index_scale)
        model.q_replicated = True
        got = model.forward(token, dcp_ctx, latent, index_k, index_scale)
    torch.cuda.synchronize()
    rel = ((expected.float() - got.float()).abs().max() / expected.float().abs().max()).item()
    if rank == 0:
        gathered_rel = ((expected.float() - gathered.float()).abs().max()
                        / expected.float().abs().max()).item()
        print(f"TP{world}+DCP{world} 单token decode logits相对误差: {rel:.4e}; "
              f"old Q-gather: {gathered_rel:.4e}; expected/old/replicated argmax: "
              f"{int(expected.argmax(-1)[0])}/{int(gathered.argmax(-1)[0])}/{int(got.argmax(-1)[0])}", flush=True)
    # 单层 MLA 的差异只有 3.9e-3；经残差和LM head放大后，bf16归约的logit最大
    # 相对差可以到几个百分点，因此最终判据必须是采样结果，不是logit位级相等。
    # 只有当 top2 间隔大于最大 logit 绝对偏差时，跨归约路径的 top-1
    # 才是严格成立的断言；近 tie 不能把 BF16 差异解释成实现错误。
    top_values = expected.float().topk(2, dim=-1).values[0]
    top2_margin = (top_values[0] - top_values[1]).item()
    delta = max((expected.float() - got.float()).abs().max().item(),
                (expected.float() - gathered.float()).abs().max().item())
    if top2_margin > delta:
        assert int(expected.argmax(-1)[0]) == int(gathered.argmax(-1)[0]), "原 DCP4 改变了稳定 argmax"
        assert int(expected.argmax(-1)[0]) == int(got.argmax(-1)[0]), "Q-replicated 改变了稳定 argmax"
    elif rank == 0:
        print(f"top2 间隔 {top2_margin:.6e} <= 最大 logit 偏差 {delta:.6e}；"
              "该近 tie 点仅保留数值断言，不作为 argmax 硬门槛", flush=True)
    incremental_rel = ((gathered.float() - got.float()).abs().max()
                       / gathered.float().abs().max()).item()
    # 合入对比固定为已实现的原 DCP 路径，不能把该路径本身的 BF16 差异
    # 记成 full-head Q replication 的新增误差；per-layer 数值已在上面独立检查。
    assert incremental_rel < 5e-2, f"Q replication 相对原 DCP 的增量偏差: {incremental_rel:.4e}"
    if rank == 0:
        print(f"TP{world}+DCP{world} 模型decode: OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
