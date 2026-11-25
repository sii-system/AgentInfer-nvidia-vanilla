import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from agent_infer.kernels.fp8_blockwise import BLOCK, dequant
from agent_infer.models.glm53_model import Glm53Model, page_size_of
from agent_infer.models.checkpoint_loader import open_checkpoint_loader
from agent_infer.runtime.cache import CacheGroupSpec


def load_model_config(path):
    # 与 runtime/config.py 相同的合并顺序：checkpoint 提供默认值，模型 YAML 覆盖。
    model = yaml.safe_load(Path(path).read_text())
    checkpoint = model["checkpoint_path"] + "/config.json"
    source = __import__("json").loads(Path(checkpoint).read_text())
    return source | source.get("text_config", {}) | model


def reduced(config, layers):
    # 用真实 indexer_types 的前若干项，保证 full/shared 分支都按真实划分被覆盖。
    result = dict(config)
    result["num_hidden_layers"] = layers
    result["indexer_types"] = config["indexer_types"][:layers]
    return result


def check_scale_orientation(config):
    # 块 scale 的方向必须是 [N/128, K/128]：块 (i, j) 同时覆盖 128 行与 128 列。
    with open_checkpoint_loader(config["checkpoint_path"]) as loader:
        name = "model.layers.3.mlp.experts.0.gate_proj"
        weight = loader.read(name + ".weight")
        scale = loader.read(name + ".weight_scale_inv")
        assert tuple(scale.shape) == (weight.shape[0] // BLOCK, weight.shape[1] // BLOCK)
        got = dequant(weight, scale)
        for row, col in ((0, 0), (BLOCK - 1, BLOCK - 1), (BLOCK, BLOCK), (weight.shape[0] - 1, weight.shape[1] - 1)):
            expected = weight[row, col].to(torch.float32) * scale[row // BLOCK, col // BLOCK]
            actual = got[row, col].to(torch.float32)
            assert torch.allclose(actual, expected.to(torch.bfloat16).to(torch.float32), rtol=0, atol=0), (
                f"块 scale 方向错误于 ({row}, {col}): {actual} != {expected}")
        assert torch.isfinite(got.to(torch.float32)).all(), "反量化出现非有限值"


def check_kv_b_split(config, world):
    # kv_b_proj 每头 448 行，块 scale 无法按头切，必须整块反量化后按头拆分。
    with open_checkpoint_loader(config["checkpoint_path"]) as loader:
        weight = loader.read("model.layers.0.self_attn.kv_b_proj.weight")
        scale = loader.read("model.layers.0.self_attn.kv_b_proj.weight_scale_inv")
    per_head = config["qk_nope_head_dim"] + config["v_head_dim"]
    assert per_head % BLOCK != 0, "本校验的前提是头边界与 128 块不对齐"
    heads = config["num_attention_heads"]
    full = dequant(weight, scale).view(heads, per_head, config["kv_lora_rank"])
    assert full.shape == (heads, per_head, config["kv_lora_rank"])
    local = heads // world
    part = full[:local]
    w_kc = part[:, :config["qk_nope_head_dim"]]
    w_vc = part[:, config["qk_nope_head_dim"]:].transpose(1, 2)
    assert w_kc.shape == (local, config["qk_nope_head_dim"], config["kv_lora_rank"])
    assert w_vc.shape == (local, config["kv_lora_rank"], config["v_head_dim"])


def check_reduced_load(config, world):
    layers = 4
    small = reduced(config, layers)
    weights = Glm53Model.load_weights(small, rank=0, world=world)
    heads = config["num_attention_heads"] // world
    for i in range(layers):
        layer = {key.split(".", 1)[1]: value for key, value in weights.items() if key.startswith(f"{i}.")}
        assert layer["q_b"][0].shape == (heads * config["qk_head_dim"], config["q_lora_rank"])
        assert layer["w_kc"].shape == (heads, config["qk_nope_head_dim"], config["kv_lora_rank"])
        assert layer["w_vc"].shape == (heads, config["kv_lora_rank"], config["v_head_dim"])
        assert layer["o"][0].shape == (config["hidden_size"], heads * config["v_head_dim"])
        if i < config["first_k_dense_replace"]:
            assert "gate" in layer and "moe_gate" not in layer
            assert layer["gate"][0].shape == (config["intermediate_size"] // world, config["hidden_size"])
        else:
            assert "moe_gate" in layer and "gate" not in layer
            assert layer["moe_gate"].dtype == torch.bfloat16
            assert layer["moe_bias"].dtype == torch.float32
            gate_up, gate_up_scale = layer["moe_gate_up"]
            assert gate_up.shape == (config["n_routed_experts"],
                                     2 * config["moe_intermediate_size"] // world, config["hidden_size"])
            assert gate_up_scale.shape == (config["n_routed_experts"],
                                           2 * config["moe_intermediate_size"] // world // BLOCK,
                                           config["hidden_size"] // BLOCK)
            assert layer["shared_down"][0].shape == (config["hidden_size"],
                                                     config["moe_intermediate_size"] // world)
        # indexer 权重只在 full 层存在，hidden 层复用前一层的 top-k
        assert ("index_wk" in layer) == (config["indexer_types"][i] == "full")
        if "index_wk" in layer:
            assert layer["index_wk"][0].shape == (config["index_head_dim"], config["hidden_size"])
            assert layer["index_wq_b"][0].shape == (config["index_n_heads"] * config["index_head_dim"],
                                                    config["q_lora_rank"])
            assert layer["index_k_norm_bias"].shape == (config["index_head_dim"],)


def check_cache_groups(config, world):
    # cache_groups 接收运行时配置：page_size 在运行时层，模型参数在 model_config 下。
    runtime = {"page_size": 64, "model_config": config}
    page = page_size_of(runtime)
    groups = Glm53Model.cache_groups(runtime, world)
    assert len(groups) == 1 and groups[0].name == "glm53"
    spec: CacheGroupSpec = groups[0]
    kinds = Glm53Model.layer_kinds(config)
    full = sum(1 for kind in kinds if kind == "full")
    latent = [t for t in spec.tensors if t.name.endswith(".latent")]
    index_k = [t for t in spec.tensors if t.name.endswith(".index_k")]
    index_scale = [t for t in spec.tensors if t.name.endswith(".index_scale")]
    assert len(latent) == config["num_hidden_layers"] == 78
    assert len(index_k) == len(index_scale) == full == 21
    for tensor in latent:
        assert tensor.shape == (page, config["kv_lora_rank"] + config["qk_rope_head_dim"])
        assert tensor.dtype == torch.bfloat16
    for tensor in index_k:
        assert tensor.shape == (page, config["index_head_dim"])
        assert tensor.dtype == torch.float8_e4m3fn
    for tensor in index_scale:
        assert tensor.shape == (page,) and tensor.dtype == torch.float32
    assert spec.policy == "full" and spec.block_tokens == page == 64
    assert spec.block_bytes == 78 * 64 * 576 * 2 + 21 * 64 * 128 + 21 * 64 * 4


def block_quant_weight(weight):
    # 权重按 128x128 块量化；N 不是 128 倍数时按 checkpoint 的做法填充末块（如 kv_a 的 576）。
    block = BLOCK
    n, k = weight.shape
    n_pad = -(-n // block) * block
    k_pad = -(-k // block) * block
    padded = torch.zeros(n_pad, k_pad, device=weight.device, dtype=weight.dtype)
    padded[:n, :k] = weight
    view = padded.view(n_pad // block, block, k_pad // block, block).permute(0, 2, 1, 3)
    scale = (view.abs().amax(dim=(2, 3)).clamp(min=1e-9) / 448.0).float()
    q = (view / scale[:, :, None, None]).to(torch.float8_e4m3fn).permute(0, 2, 1, 3).reshape(n_pad, k_pad)
    return q[:n, :k].contiguous(), scale.contiguous()


def check_fp8_linear():
    # fp8 块量化线性层：激活按 token 分组量化，权重按 128x128 块，与按块反量化的参考对齐。
    from agent_infer.kernels import fp8_blockwise

    torch.manual_seed(7)
    for m, k, n in ((256, 512, 256), (8, 2048, 1024)):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.1
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.1
        wq, ws = block_quant_weight(w)
        got = fp8_blockwise.linear(x, wq, ws)
        q, s = fp8_blockwise.per_token_group_quant(x)
        act = q.to(torch.float32) * s.repeat_interleave(BLOCK, 1)
        ref = act @ fp8_blockwise.dequant(wq, ws).to(torch.float32).t()
        rel = ((got.to(torch.float32) - ref).abs().max() / ref.abs().max()).item()
        assert rel < 2e-2, f"fp8 线性层偏差过大: M={m} K={k} N={n} rel={rel}"


def build_mla_layer(config, world, device="cuda"):
    # 合成一层 MLA 权重（q_a/kv_a/q_b/o 走 fp8 块量化，w_kc/w_vc 为 bf16 派生）。
    from agent_infer.kernels import fp8_blockwise

    torch.manual_seed(11)
    heads = config["num_attention_heads"] // world
    hidden, q_lora = config["hidden_size"], config["q_lora_rank"]
    kv_lora, rope_dim = config["kv_lora_rank"], config["qk_rope_head_dim"]
    qk_nope, v_dim = config["qk_nope_head_dim"], config["v_head_dim"]

    def quant(n, k):
        return block_quant_weight((torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.05))

    def plain(n):
        return torch.randn(n, device=device, dtype=torch.bfloat16) * 0.1 + 1.0

    layer = SimpleNamespace(
        q_a=quant(q_lora, hidden),
        q_a_norm=plain(q_lora),
        q_b=quant(heads * (qk_nope + rope_dim), q_lora),
        kv_a=quant(kv_lora + rope_dim, hidden),
        kv_a_norm=plain(kv_lora),
        w_kc=torch.randn(heads, qk_nope, kv_lora, device=device, dtype=torch.bfloat16) * 0.05,
        w_vc=torch.randn(heads, kv_lora, v_dim, device=device, dtype=torch.bfloat16) * 0.05,
        o=quant(hidden, heads * v_dim),
    )
    return layer


def check_mla(config, world):
    # 与显式展开 k/v 的参考实现对照，验证吸收、RoPE、缩放与 w_vc 转置。
    from agent_infer.kernels import fp8_blockwise

    model = Glm53Model.__new__(Glm53Model)
    model.config, model.rank, model.world, model.group = config, 0, world, None
    model.heads = config["num_attention_heads"] // world
    tokens, history = 4, 64
    heads = model.heads
    qk_nope, rope_dim = config["qk_nope_head_dim"], config["qk_rope_head_dim"]
    kv_lora, v_dim = config["kv_lora_rank"], config["v_head_dim"]
    layer = build_mla_layer(config, world)

    x_norm = torch.randn(tokens, config["hidden_size"], device="cuda", dtype=torch.bfloat16) * 0.1
    latent_nope = torch.randn(history, kv_lora, device="cuda", dtype=torch.bfloat16) * 0.1
    k_pe_hist = torch.randn(history, rope_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    positions = torch.arange(history - tokens, history, device="cuda", dtype=torch.int64)
    latent = torch.cat((latent_nope, k_pe_hist), dim=-1)

    # 每行可见历史是因果前缀，用 -1 填充到统一宽度、有效项保持在前。
    slot_indices = torch.full((tokens, history), -1, dtype=torch.int32, device="cuda")
    for t in range(tokens):
        visible = int(positions[t].item()) + 1
        slot_indices[t, :visible] = torch.arange(visible, device="cuda", dtype=torch.int32)
    slot_lens = (positions + 1).to(torch.int32)
    write_rows = torch.arange(history - tokens, history, device="cuda", dtype=torch.int64)
    got, row, _ = model.mla(layer, x_norm, positions, latent, write_rows, slot_indices, slot_lens)

    # 参考：独立算一遍 q_abs / q_pe，再对全部历史做 softmax 与加权求和。
    q_lora = model.norm(fp8_blockwise.linear(x_norm, *layer.q_a), layer.q_a_norm)
    q = fp8_blockwise.linear(q_lora, *layer.q_b).view(tokens, heads, qk_nope + rope_dim)
    kv_a = fp8_blockwise.linear(x_norm, *layer.kv_a)
    kv_new = model.norm(kv_a[:, :kv_lora], layer.kv_a_norm)
    k_pe_new = kv_a[:, kv_lora:].unsqueeze(1)
    q_pe, k_pe_new = model.rope(q[..., qk_nope:].contiguous(), k_pe_new, positions)
    row_expect = torch.cat((kv_new, k_pe_new.squeeze(1)), dim=-1)
    assert torch.allclose(row.to(torch.float32), row_expect.to(torch.float32), atol=1e-3), \
        "latent 行的拼接顺序或 RoPE 结果与参考不一致"

    nope_now = latent[:, :kv_lora].to(torch.float32)
    pe_now = latent[:, kv_lora:].to(torch.float32)
    q_abs = torch.einsum("thd,hdk->thk", q[..., :qk_nope].to(torch.float32), layer.w_kc.to(torch.float32))
    scores = torch.einsum("thk,sk->ths", q_abs, nope_now)
    scores += torch.einsum("thd,sd->ths", q_pe.to(torch.float32), pe_now)
    # 因果掩码：第 t 行只能看到 positions[t] 及其之前的历史。
    causal = torch.zeros(tokens, history, dtype=torch.bool, device="cuda")
    for t in range(tokens):
        causal[t, :int(positions[t].item()) + 1] = True
    scores = scores.masked_fill(~causal.unsqueeze(1), float("-inf"))
    probs = torch.softmax(scores * config["qk_head_dim"] ** -0.5, dim=-1)
    # 先在 latent 空间对历史加权求和，再乘 w_vc 回到 v 空间（与吸收式等价）。
    context = torch.einsum("ths,sk->thk", probs, nope_now)
    value = torch.einsum("thk,hkv->thv", context, layer.w_vc.to(torch.float32))
    expect = fp8_blockwise.linear(value.to(torch.bfloat16).flatten(1), *layer.o)

    rel = ((got.to(torch.float32) - expect.to(torch.float32)).abs().max()
           / expect.to(torch.float32).abs().max()).item()
    assert rel < 5e-2, f"MLA 与参考偏差过大: rel={rel}"


def build_indexer_layer(config, device="cuda"):
    from agent_infer.kernels import fp8_blockwise

    torch.manual_seed(31)
    hidden = config["hidden_size"]
    n_heads = config["index_n_heads"]
    head_dim = config["index_head_dim"]
    tok = torch.bfloat16

    def quant(n, k):
        return block_quant_weight(torch.randn(n, k, device=device, dtype=tok) * 0.05)

    return SimpleNamespace(
        index_wk=quant(head_dim, hidden),
        index_weights_proj=torch.randn(n_heads, hidden, device=device, dtype=tok) * 0.1,
        index_wq_b=quant(n_heads * head_dim, config["q_lora_rank"]),
        index_k_norm=torch.randn(head_dim, device=device, dtype=tok) * 0.1 + 1.0,
        index_k_norm_bias=torch.randn(head_dim, device=device, dtype=tok) * 0.01,
    )


def check_indexer(config, world):
    # 校验 indexer 的组成：LayerNorm(含 bias, eps=1e-6)、RoPE 只转前 64 维、三个缩放因子。
    import torch.nn.functional as F
    from agent_infer.kernels import fp8_blockwise

    model = Glm53Model.__new__(Glm53Model)
    model.config, model.rank, model.world, model.group = config, 0, world, None
    model.heads = config["num_attention_heads"] // world
    layer = build_indexer_layer(config)
    tokens, history = 4, 96
    head_dim, n_heads = config["index_head_dim"], config["index_n_heads"]
    rope_dim = config["qk_rope_head_dim"]

    x_norm = torch.randn(tokens, config["hidden_size"], device="cuda", dtype=torch.bfloat16) * 0.1
    q_lora_in = torch.randn(tokens, config["q_lora_rank"], device="cuda", dtype=torch.bfloat16) * 0.1
    positions = torch.arange(history - tokens, history, device="cuda", dtype=torch.int64)
    # 历史行的 index-K 预置为随机 fp8 与逐行 scale
    index_k = (torch.randn(history, head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
               ).to(torch.float8_e4m3fn)
    index_scale = torch.rand(history, device="cuda", dtype=torch.float32) * 0.01 + 1e-4
    write_rows = torch.arange(history - tokens, history, device="cuda", dtype=torch.int64)
    visible = (torch.zeros(tokens, device="cuda", dtype=torch.int32),
               (positions + 1).to(torch.int32))
    logits = model.indexer(layer, x_norm, q_lora_in, positions, index_k, index_scale,
                           write_rows, visible)
    assert tuple(logits.shape) == (tokens, history), tuple(logits.shape)

    # 参考：独立重算 k/q、RoPE、量化与加权，逐步展开打分公式。
    k = fp8_blockwise.linear(x_norm, *layer.index_wk).float()
    k = F.layer_norm(k, (head_dim,), layer.index_k_norm.float(),
                     layer.index_k_norm_bias.float(), 1e-6).to(torch.bfloat16)
    k = model.rope_tail(k.unsqueeze(1), positions, rope_dim).squeeze(1)
    k_fp8, k_scale = fp8_blockwise.per_token_group_quant(k)
    q = fp8_blockwise.linear(q_lora_in, *layer.index_wq_b).view(-1, n_heads, head_dim)
    q = model.rope_tail(q, positions, rope_dim)
    q_fp8, q_scale = fp8_blockwise.per_token_group_quant(q.reshape(-1, head_dim))
    gate = torch.mm(x_norm, layer.index_weights_proj.t(), out_dtype=torch.float32)
    weights = gate * (n_heads ** -0.5) * q_scale.view(-1, n_heads) * (head_dim ** -0.5)
    k_all = torch.cat((index_k[:history - tokens], k_fp8), dim=0).float()
    scale_all = torch.cat((index_scale[:history - tokens], k_scale.squeeze(-1)), dim=0)
    q_flat = q_fp8.view(tokens, n_heads, head_dim)
    scores = torch.relu(torch.einsum("thd,sd->ths", q_flat.float(), k_all))
    ref = (scores * weights.unsqueeze(-1)).sum(1) * scale_all.unsqueeze(0)
    causal = torch.zeros(tokens, history, dtype=torch.bool, device="cuda")
    for t in range(tokens):
        causal[t, :int(positions[t].item()) + 1] = True
    rel = ((logits - ref)[causal].abs().max() / ref[causal].abs().max()).item()
    assert rel < 3e-2, f"indexer 打分与参考偏差过大: rel={rel}"

    # top-k 槽位必须是有效、无重复、且越界项集中在尾部（kv_indptr 依赖这个前缀不变式）
    slots, lengths = model.topk_slots(logits, visible, config["index_topk"])
    for t in range(tokens):
        count = int(lengths[t])
        valid = slots[t, :count]
        assert (valid >= 0).all() and (valid < int(positions[t]) + 1).all(), "top-k 越界"
        assert len(torch.unique(valid)) == count, "top-k 出现重复槽位"
        assert (slots[t, count:] == -1).all(), "越界项必须填 -1 且集中在尾部"


def reduced_moe_config():
    # 缩小维度只为让 MoE 校验跑得快，路由与专家计算的过程与真实配置一致。
    return {
        "hidden_size": 512, "moe_intermediate_size": 256, "n_routed_experts": 16,
        "num_experts_per_tok": 4, "routed_scaling_factor": 2.5, "norm_topk_prob": True,
        "scoring_func": "sigmoid", "topk_method": "noaux_tc", "n_group": 1, "topk_group": 1,
    }


def build_moe_layer(cfg, world, device="cuda"):
    from agent_infer.kernels import fp8_blockwise

    torch.manual_seed(23)
    experts, hidden = cfg["n_routed_experts"], cfg["hidden_size"]
    width, tok = cfg["moe_intermediate_size"] // world, torch.bfloat16

    def quant(n, k):
        return block_quant_weight(torch.randn(n, k, device=device, dtype=tok) * 0.05)

    gate_up = [quant(2 * width, hidden) for _ in range(experts)]
    down = [quant(hidden, width) for _ in range(experts)]
    return SimpleNamespace(
        moe_gate=torch.randn(experts, hidden, device=device, dtype=tok) * 0.1,
        moe_bias=torch.randn(experts, device=device, dtype=torch.float32) * 0.05,
        moe_gate_up=(torch.stack([q for q, _ in gate_up]), torch.stack([s for _, s in gate_up])),
        moe_down=(torch.stack([q for q, _ in down]), torch.stack([s for _, s in down])),
        shared_gate=quant(width, hidden),
        shared_up=quant(width, hidden),
        shared_down=quant(hidden, width),
    )


def check_moe(world):
    # 与显式逐专家展开的参考对照，验证 noaux_tc 路由、归一化与专家 FFN。
    from agent_infer.kernels import fp8_blockwise

    cfg = reduced_moe_config()
    model = Glm53Model.__new__(Glm53Model)
    model.config, model.world, model.rank, model.group = cfg, world, 0, None
    layer = build_moe_layer(cfg, world)
    tokens, hidden, width = 6, cfg["hidden_size"], cfg["moe_intermediate_size"] // world
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    got = model.moe(layer, x)

    # 参考路由
    logits = torch.mm(x, layer.moe_gate.t(), out_dtype=torch.float32)
    scores = torch.sigmoid(logits)
    ids = torch.topk(scores + layer.moe_bias, cfg["num_experts_per_tok"], dim=-1).indices
    w = scores.gather(-1, ids)
    w = w / (w.sum(-1, keepdim=True) + 1e-20)
    w = w * cfg["routed_scaling_factor"]
    # 参考专家 FFN：按块反量化后显式矩阵乘
    ref = torch.zeros(tokens, hidden, device="cuda", dtype=torch.float32)
    for t in range(tokens):
        for slot in range(cfg["num_experts_per_tok"]):
            e = int(ids[t, slot])
            up_w = fp8_blockwise.dequant(*model.expert_slice(layer.moe_gate_up, e)).float()
            down_w = fp8_blockwise.dequant(*model.expert_slice(layer.moe_down, e)).float()
            h = up_w @ x[t].float()
            act = torch.nn.functional.silu(h[:width]) * h[width:]
            ref[t] += w[t, slot] * (down_w @ act)
    sg = fp8_blockwise.dequant(*layer.shared_gate).float()
    su = fp8_blockwise.dequant(*layer.shared_up).float()
    sd = fp8_blockwise.dequant(*layer.shared_down).float()
    sh = torch.nn.functional.silu(x.float() @ sg.t()) * (x.float() @ su.t())
    ref += sh @ sd.t()

    rel = ((got.float() - ref).abs().max() / ref.abs().max()).item()
    assert rel < 5e-2, f"MoE 与参考偏差过大: rel={rel}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="configs/glm53.yaml")
    parser.add_argument("--world", type=int, default=8)
    parser.add_argument("--skip-load", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "需要 GPU"
    config = load_model_config(args.model)
    print("model:", config["name"], "world:", args.world)

    check_scale_orientation(config)
    print("块 scale 方向: OK")
    check_kv_b_split(config, args.world)
    print("kv_b_proj 按头拆分: OK")
    check_cache_groups(config, args.world)
    print("缓存组: OK")
    check_fp8_linear()
    print("fp8 块量化线性层: OK")
    check_mla(config, args.world)
    print("MLA 吸收式注意力: OK")
    check_indexer(config, args.world)
    print("DSA indexer 打分与 top-k: OK")
    # MoE 校验固定 world=1：中间维必须保持 128 的整数倍才能分组量化，TP 语义在并行校验里覆盖。
    check_moe(1)
    print("MoE 路由与专家 FFN: OK")
    if not args.skip_load:
        check_reduced_load(config, args.world)
        print("缩配权重加载: OK")
    print("全部通过")


if __name__ == "__main__":
    main()
