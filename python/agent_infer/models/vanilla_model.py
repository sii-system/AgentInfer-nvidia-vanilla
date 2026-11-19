from contextlib import ExitStack
from types import SimpleNamespace

import flashinfer
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from agent_infer.models.checkpoint_loader import open_checkpoint_loader
from agent_infer.runtime.cache import CacheGroupSpec, CacheTensorSpec


def random_model(config):
    # 各 rank 生成同一份 CPU 权重后切片，保证不同 TP 大小代表同一模型。
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(config.get("seed", 42))
        return Qwen3ForCausalLM(Qwen3Config(**config)).to(dtype=torch.bfloat16)


class VanillaModel:
    # 采用 Qwen3-0.6B 结构，提供默认 Dense decoder-only 前向与 TP 权重切片。
    weight_layout_version = 1

    def __init__(self, config, rank=0, world=1, group=None, weights=None):
        self.config, self.rank, self.world, self.group = config, rank, world, group
        self.q_heads = config["num_attention_heads"] // world
        self.kv_heads = max(1, config["num_key_value_heads"] // world)
        self.local_vocab = config["vocab_size"] // world
        self.vocab_start = rank * self.local_vocab
        self.bind_weights(self.load_weights(config, rank, world) if weights is None else weights)

    @staticmethod
    def load_weights(c, rank, world):
        d = c["head_dim"]
        q_heads = c["num_attention_heads"] // world
        kv_heads = max(1, c["num_key_value_heads"] // world)
        kv_rank = rank if c["num_key_value_heads"] >= world else rank // (world // c["num_key_value_heads"])
        local_vocab = c["vocab_size"] // world
        width = c["intermediate_size"] // world
        with ExitStack() as stack:
            loader = (stack.enter_context(open_checkpoint_loader(c["checkpoint_path"]))
                      if "checkpoint_path" in c else None)
            source = None if loader else random_model(c).state_dict()

            def weight(name, axis=None, start=0, size=None):
                if loader:
                    return loader.cuda(name, axis, start, size)
                tensor = source[name]
                if axis is not None:
                    tensor = tensor.narrow(axis, start, size)
                return tensor.to("cuda").contiguous()

            vocab_start = rank * local_vocab
            weights = {"embedding": weight("model.embed_tokens.weight", 0, vocab_start, local_vocab),
                       "final_norm": weight("model.norm.weight")}
            if not c["tie_word_embeddings"]:
                weights["lm_head"] = weight("lm_head.weight", 0, vocab_start, local_vocab)
            for i in range(c["num_hidden_layers"]):
                prefix = f"model.layers.{i}."
                q = weight(prefix + "self_attn.q_proj.weight", 0, rank * q_heads * d, q_heads * d)
                k = weight(prefix + "self_attn.k_proj.weight", 0, kv_rank * kv_heads * d, kv_heads * d)
                v = weight(prefix + "self_attn.v_proj.weight", 0, kv_rank * kv_heads * d, kv_heads * d)
                layer = dict(
                    qkv=torch.cat((q, k, v)),
                    o=weight(prefix + "self_attn.o_proj.weight", 1, rank * q_heads * d, q_heads * d),
                    q_norm=weight(prefix + "self_attn.q_norm.weight"),
                    k_norm=weight(prefix + "self_attn.k_norm.weight"),
                    input_norm=weight(prefix + "input_layernorm.weight"),
                    post_norm=weight(prefix + "post_attention_layernorm.weight"),
                    gate=weight(prefix + "mlp.gate_proj.weight", 0, rank * width, width),
                    up=weight(prefix + "mlp.up_proj.weight", 0, rank * width, width),
                    down=weight(prefix + "mlp.down_proj.weight", 1, rank * width, width))
                weights.update((f"{i}.{name}", tensor) for name, tensor in layer.items())
        return weights

    def bind_weights(self, weights):
        self.embedding = weights["embedding"]
        self.lm_head = self.embedding if self.config["tie_word_embeddings"] else weights["lm_head"]
        self.final_norm = weights["final_norm"]
        self.layers = [SimpleNamespace() for _ in range(self.config["num_hidden_layers"])]
        for key, tensor in weights.items():
            if "." in key:
                layer, name = key.split(".", 1)
                setattr(self.layers[int(layer)], name, tensor)

    @staticmethod
    def cache_groups(config, world):
        c = config["model_config"]
        shape = (config["page_size"], max(1, c["num_key_value_heads"] // world), c["head_dim"])
        return (CacheGroupSpec(0, "full", config["page_size"], tuple(
            CacheTensorSpec(f"{layer}.{kind}", shape, torch.bfloat16)
            for layer in range(c["num_hidden_layers"]) for kind in ("key", "value"))),)

    def reduce(self, tensor):
        if self.world > 1:
            dist.all_reduce(tensor, group=self.group)
        return tensor

    def row_linear(self, x, weight):
        # TP 部分和用 FP32 归并，完整投影结束后再舍入到隐藏状态 dtype。
        partial = torch.mm(x, weight.t(), out_dtype=torch.float32)
        return self.reduce(partial).to(x.dtype)

    @torch.inference_mode()
    def forward(self, tokens, ctx, keys, values):
        c = self.config
        local = tokens - self.vocab_start
        x = F.embedding(local.clamp(0, self.local_vocab - 1), self.embedding)
        x = self.reduce(x * ((local >= 0) & (local < self.local_vocab)).unsqueeze(-1))
        d, eps = c["head_dim"], c["rms_norm_eps"]
        cache = ctx.cache_groups[0]
        blocks, offsets = cache.writes // keys[0].shape[1], cache.writes % keys[0].shape[1]
        for i, layer in enumerate(self.layers):
            norm = flashinfer.rmsnorm(x, layer.input_norm, eps)
            q, k, v = F.linear(norm, layer.qkv).split((self.q_heads * d, self.kv_heads * d, self.kv_heads * d), -1)
            q = flashinfer.rmsnorm(q.reshape(-1, d), layer.q_norm, eps).view(-1, self.q_heads, d)
            k = flashinfer.rmsnorm(k.reshape(-1, d), layer.k_norm, eps).view(-1, self.kv_heads, d)
            q, k = flashinfer.rope.apply_rope_pos_ids(q, k, ctx.positions, rope_theta=c["rope_theta"])
            keys[i][blocks, offsets] = k
            values[i][blocks, offsets] = v.view(-1, self.kv_heads, d)
            attention = cache.attention.run(q, (keys[i], values[i]))
            x = x + self.row_linear(attention.flatten(1), layer.o)
            norm = flashinfer.rmsnorm(x, layer.post_norm, eps)
            x = x + self.row_linear(F.silu(F.linear(norm, layer.gate)) * F.linear(norm, layer.up), layer.down)
        if not ctx.plan.sample_rows:
            return torch.empty((0, c["vocab_size"]), device="cuda", dtype=torch.float32)
        norm = flashinfer.rmsnorm(x[ctx.sample_rows], self.final_norm, eps)
        logits = F.linear(norm, self.lm_head).float()
        if self.world > 1:
            gathered = [torch.empty_like(logits) for _ in range(self.world)]
            dist.all_gather(gathered, logits, group=self.group)
            logits = torch.cat(gathered, -1)
        return logits
