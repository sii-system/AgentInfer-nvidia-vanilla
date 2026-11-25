import argparse
from pathlib import Path

import torch
import yaml

from agent_infer.models.glm53_model import BLOCK, Glm53Model, dequant_block_fp8, page_size_of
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
        got = dequant_block_fp8(weight, scale)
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
    full = dequant_block_fp8(weight, scale).view(heads, per_head, config["kv_lora_rank"])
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
            assert gate_up.shape == (2 * config["n_routed_experts"],
                                     config["moe_intermediate_size"] // world, config["hidden_size"])
            assert gate_up_scale.shape == (2 * config["n_routed_experts"],
                                           config["moe_intermediate_size"] // world // BLOCK,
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
    latent = [t for t in spec.tensors if t.name.endswith(".latent")]
    index = [t for t in spec.tensors if t.name.endswith(".index_row")]
    assert len(latent) == config["num_hidden_layers"] == 78
    assert len(index) == sum(1 for kind in kinds if kind == "full") == 21
    for tensor in latent:
        assert tensor.shape == (page, config["kv_lora_rank"] + config["qk_rope_head_dim"])
        assert tensor.dtype == torch.bfloat16
    for tensor in index:
        assert tensor.shape == (page, config["index_head_dim"] + 4)
        assert tensor.dtype == torch.uint8
    assert spec.policy == "full" and spec.block_tokens == page == 64
    assert spec.block_bytes == 78 * 64 * 576 * 2 + 21 * 64 * 132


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
    if not args.skip_load:
        check_reduced_load(config, args.world)
        print("缩配权重加载: OK")
    print("全部通过")


if __name__ == "__main__":
    main()
