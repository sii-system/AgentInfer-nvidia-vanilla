from contextlib import ExitStack
from types import SimpleNamespace

import torch

from agent_infer.models.checkpoint_loader import open_checkpoint_loader
from agent_infer.runtime.cache import CacheGroupSpec, CacheTensorSpec

FP8_DTYPE = torch.float8_e4m3fn
BLOCK = 128


def dequant_block_fp8(weight, scale):
    # weight [N, K] fp8，scale [ceil(N/128), ceil(K/128)] fp32，块内共用同一 scale。
    n, k = weight.shape
    rows, cols = -(-n // BLOCK), -(-k // BLOCK)
    assert tuple(scale.shape) == (rows, cols), f"块 scale 形状不匹配: {tuple(scale.shape)} vs {(rows, cols)}"
    expanded = scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:n, :k]
    return (weight.to(torch.float32) * expanded).to(torch.bfloat16)


def page_size_of(config):
    size = config["page_size"]
    # deep_gemm 的 paged MQA logits 与块内 scale 布局都以 64 token 为一页。
    assert size == 64, f"GLM-5.3 要求 page_size 为 64，实际 {size}"
    return size


class Glm53Model:
    # GLM-5.3：MLA + DSA 稀疏注意力 + 256 选 8 MoE + 共享专家 + FP8 块量化。
    weight_layout_version = 1

    def __init__(self, config, rank=0, world=1, group=None, weights=None):
        self.config, self.rank, self.world, self.group = config, rank, world, group
        self.heads = config["num_attention_heads"] // world
        assert config["num_attention_heads"] % world == 0
        self.local_vocab = config["vocab_size"] // world
        self.vocab_start = rank * self.local_vocab
        self.bind_weights(self.load_weights(config, rank, world) if weights is None else weights)

    @staticmethod
    def layer_kinds(config):
        kinds = config["indexer_types"]
        assert len(kinds) == config["num_hidden_layers"], "indexer_types 长度必须等于层数"
        assert set(kinds) <= {"full", "shared"}
        for index, kind in enumerate(kinds):
            dense = index < config["first_k_dense_replace"]
            assert kind == "full" or not dense, f"dense 层 {index} 不能是 shared indexer"
        return tuple(kinds)

    @staticmethod
    def load_weights(c, rank, world):
        hidden = c["hidden_size"]
        heads = c["num_attention_heads"] // world
        qk = c["qk_nope_head_dim"]
        rope = c["qk_rope_head_dim"]
        v_dim = c["v_head_dim"]
        kv_b_out = qk + v_dim
        dense_width = c["intermediate_size"] // world
        moe_width = c["moe_intermediate_size"] // world
        local_vocab = c["vocab_size"] // world
        for name, size in (("attention", heads * (qk + rope)), ("kv_b", heads * kv_b_out),
                           ("o_proj", heads * v_dim), ("dense", dense_width), ("moe", moe_width)):
            assert size % BLOCK == 0, f"{name} 的 TP 切片 {size} 必须是 {BLOCK} 的整数倍"
        kinds = Glm53Model.layer_kinds(c)

        with ExitStack() as stack:
            loader = stack.enter_context(open_checkpoint_loader(c["checkpoint_path"]))

            def raw(name):
                return loader.read(name)

            def fp8(name, axis=None, start=0, size=None):
                # 权重按元素切分，块 scale 按 128 块切分：两者起点与长度都要除以 BLOCK。
                weight = loader.read(name + ".weight", axis, start, size)
                if axis is None:
                    scale = loader.read(name + ".weight_scale_inv")
                else:
                    scale = loader.read(name + ".weight_scale_inv", axis, start // BLOCK, size // BLOCK)
                assert weight.dtype == FP8_DTYPE, f"{name} 不是 fp8: {weight.dtype}"
                return weight.contiguous(), scale.contiguous()

            weights = {
                "embedding": loader.cuda("model.embed_tokens.weight", 0, rank * local_vocab, local_vocab),
                "final_norm": loader.cuda("model.norm.weight"),
                "lm_head": loader.cuda("lm_head.weight", 0, rank * local_vocab, local_vocab),
            }
            for i in range(c["num_hidden_layers"]):
                prefix = f"model.layers.{i}."
                entry = {
                    "input_norm": raw(prefix + "input_layernorm.weight"),
                    "post_norm": raw(prefix + "post_attention_layernorm.weight"),
                    # q_a/kv_a 是 ReplicatedLinear：latent 维不切，indexer 也要读全量
                    "q_a": fp8(prefix + "self_attn.q_a_proj"),
                    "q_a_norm": raw(prefix + "self_attn.q_a_layernorm.weight"),
                    "q_b": fp8(prefix + "self_attn.q_b_proj", 0, rank * heads * (qk + rope), heads * (qk + rope)),
                    "kv_a": fp8(prefix + "self_attn.kv_a_proj_with_mqa"),
                    "kv_a_norm": raw(prefix + "self_attn.kv_a_layernorm.weight"),
                    # o_proj 按输入维（头）切分
                    "o": fp8(prefix + "self_attn.o_proj", 1, rank * heads * v_dim, heads * v_dim),
                }
                # kv_b_proj 每头 448 行，448 不是 128 的整数倍，块 scale 无法按头切；
                # 整块反量化后再取本地头。
                kv_b_weight, kv_b_scale = fp8(prefix + "self_attn.kv_b_proj")
                kv_b = dequant_block_fp8(kv_b_weight, kv_b_scale)
                del kv_b_weight, kv_b_scale
                kv_b = kv_b.view(-1, kv_b_out, c["kv_lora_rank"])[rank * heads:(rank + 1) * heads]
                entry["w_kc"] = kv_b[:, :qk].contiguous()
                entry["w_vc"] = kv_b[:, qk:].transpose(1, 2).contiguous()
                del kv_b
                if kinds[i] == "full":
                    entry.update(
                        index_wk=fp8(prefix + "self_attn.indexer.wk"),
                        # SGLang 的融合路径把 wk/weights_proj 反量化成 bf16，前向用 fp32 输出
                        index_weights_proj=raw(prefix + "self_attn.indexer.weights_proj.weight"),
                        index_wq_b=fp8(prefix + "self_attn.indexer.wq_b"),
                        index_k_norm=raw(prefix + "self_attn.indexer.k_norm.weight"),
                        index_k_norm_bias=raw(prefix + "self_attn.indexer.k_norm.bias"),
                    )
                if i < c["first_k_dense_replace"]:
                    entry.update(
                        gate=fp8(prefix + "mlp.gate_proj", 0, rank * dense_width, dense_width),
                        up=fp8(prefix + "mlp.up_proj", 0, rank * dense_width, dense_width),
                        down=fp8(prefix + "mlp.down_proj", 1, rank * dense_width, dense_width),
                    )
                else:
                    entry.update(
                        moe_gate=raw(prefix + "mlp.gate.weight"),
                        moe_bias=raw(prefix + "mlp.gate.e_score_correction_bias"),
                        moe_gate_up=Glm53Model.expert_gate_up(loader, prefix + "mlp.experts.", c, moe_width, rank),
                        moe_down=Glm53Model.expert_down(loader, prefix + "mlp.experts.", c, moe_width, rank),
                        shared_gate=fp8(prefix + "mlp.shared_experts.gate_proj", 0, rank * moe_width, moe_width),
                        shared_up=fp8(prefix + "mlp.shared_experts.up_proj", 0, rank * moe_width, moe_width),
                        shared_down=fp8(prefix + "mlp.shared_experts.down_proj", 1, rank * moe_width, moe_width),
                    )
                weights.update((f"{i}.{name}", tensor) for name, tensor in entry.items())
                assert len(entry) >= 9, f"层 {i} 权重项过少"
        return weights

    @staticmethod
    def expert_gate_up(loader, prefix, c, moe_width, rank):
        # 专家不切分，只切中间维；gate 与 up 按输出维切同一个 128 对齐区间。
        experts = c["n_routed_experts"]
        gate, up, scale_gate, scale_up = [], [], [], []
        for e in range(experts):
            base = f"{prefix}{e}."
            gate.append(loader.read(base + "gate_proj.weight", 0, rank * moe_width, moe_width))
            up.append(loader.read(base + "up_proj.weight", 0, rank * moe_width, moe_width))
            scale_gate.append(loader.read(base + "gate_proj.weight_scale_inv", 0,
                                          rank * moe_width // BLOCK, moe_width // BLOCK))
            scale_up.append(loader.read(base + "up_proj.weight_scale_inv", 0,
                                        rank * moe_width // BLOCK, moe_width // BLOCK))
        stacked = torch.stack(gate + up)
        return stacked.contiguous(), torch.stack(scale_gate + scale_up).contiguous()

    @staticmethod
    def expert_down(loader, prefix, c, moe_width, rank):
        experts = c["n_routed_experts"]
        down, scale = [], []
        for e in range(experts):
            base = f"{prefix}{e}."
            down.append(loader.read(base + "down_proj.weight", 1, rank * moe_width, moe_width))
            scale.append(loader.read(base + "down_proj.weight_scale_inv", 1,
                                     rank * moe_width // BLOCK, moe_width // BLOCK))
        return torch.stack(down).contiguous(), torch.stack(scale).contiguous()

    def bind_weights(self, weights):
        self.embedding = weights["embedding"]
        self.lm_head = weights["lm_head"]
        self.final_norm = weights["final_norm"]
        self.layers = [SimpleNamespace() for _ in range(self.config["num_hidden_layers"])]
        for key, value in weights.items():
            if "." not in key:
                continue
            index, name = key.split(".", 1)
            setattr(self.layers[int(index)], name, value)

    @staticmethod
    def cache_groups(config, world):
        model = config["model_config"]
        page = page_size_of(config)
        kinds = Glm53Model.layer_kinds(model)
        latent_dim = model["kv_lora_rank"] + model["qk_rope_head_dim"]
        index_row = model["index_head_dim"] + 4
        tensors = [CacheTensorSpec(f"{i}.latent", (page, latent_dim), torch.bfloat16)
                   for i in range(model["num_hidden_layers"])]
        tensors += [CacheTensorSpec(f"{i}.index_row", (page, index_row), torch.uint8)
                    for i, kind in enumerate(kinds) if kind == "full"]
        # latent 与 index-K 必须同组：DSA 的 top-k 槽位要直接索引 latent 行。
        return (CacheGroupSpec(0, "glm53", page, tuple(tensors)),)

    def reduce(self, tensor):
        if self.world > 1:
            import torch.distributed as dist

            dist.all_reduce(tensor, group=self.group)
        return tensor
