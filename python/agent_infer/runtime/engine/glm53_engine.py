import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from agent_infer.kernels.sampling import sample
from agent_infer.models.glm53_model import Glm53Model, page_size_of
from agent_infer.runtime.cache import build_pool
from .base import Engine


class Glm53Engine(Engine):
    # GLM-5.3：一个缓存组同时承载 latent 与 index-K，全部张量按物理槽位寻址。
    model_type = Glm53Model

    def __init__(self, config, rank=0, world=1, group=None):
        self.config, self.rank, self.world, self.group = config, rank, world, group
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.weight_lease = None
        with torch.cuda.stream(self.stream):
            model_config = config["model_config"]
            if address := os.environ.get("DEVICE_WEIGHT_CACHE_SOCKET"):
                from agent_infer.runtime.weight_cache import deployment_key
                from agent_infer.utils.weight_cache.device_weight_cache.client import Lease

                key = deployment_key(self.model_type, model_config, world)
                self.weight_lease = Lease(address, key, rank)
                self.model = self.model_type(model_config, rank, world, group,
                                             weights=self.weight_lease.weights)
            else:
                self.model = self.model_type(model_config, rank, world, group)
            self.cache_groups = self.model_type.cache_groups(config, world)
            self.cache_pool = build_pool(config, self.cache_groups)
            self.cache_pool.allocate()
            self.bind_cache()
            self.last_sampled_tokens = torch.zeros(config["max_requests"], device="cuda",
                                                   dtype=torch.int64)
        self.stream.synchronize()

    def bind_cache(self):
        model = self.config["model_config"]
        layers = model["num_hidden_layers"]
        kinds = Glm53Model.layer_kinds(model)
        # token_major 池下每个张量已是 [槽位数, 维度] 的连续视图，槽位即行号。
        self.latent = tuple(self.cache_pool.view(0, f"{i}.latent") for i in range(layers))
        self.index_k = tuple(self.cache_pool.view(0, f"{i}.index_k")
                             for i, kind in enumerate(kinds) if kind == "full")
        self.index_scale = tuple(self.cache_pool.view(0, f"{i}.index_scale")
                                 for i, kind in enumerate(kinds) if kind == "full")

    @staticmethod
    def _as_list(values):
        # C++ 侧的页表是 std::vector<int>，到 Python 已是 list；张量形式则取回主机。
        return values.tolist() if hasattr(values, "tolist") else list(values)

    def slot_table(self, group, plan):
        # 把每个请求页表展开成 位置 → 物理槽位，供稀疏索引回映。
        page = page_size_of(self.config)
        pages = self._as_list(group.indices)
        indptr = self._as_list(group.indptr)
        qo = self._as_list(plan.qo_indptr)
        tables = []
        for r in range(len(qo) - 1):
            owned = pages[indptr[r]:indptr[r + 1]]
            slots = [p * page + off for p in owned for off in range(page)]
            tables.append(torch.tensor(slots, dtype=torch.int32, device="cuda"))
        return tables

    def prepare_context(self, plan, graph=None):
        assert graph is None, "GLM-5.3 暂不支持 decode CUDA graph"
        ctx = SimpleNamespace(plan=plan, host=[], done=torch.cuda.Event())

        def host(values, dtype):
            tensor = torch.tensor(values, dtype=dtype, pin_memory=True)
            ctx.host.append(tensor)
            return tensor

        def device(values, dtype=torch.int64):
            return host(values, dtype).to("cuda", non_blocking=True)

        ctx.sample_slots = device(plan.sample_slots)
        ctx.greedy = all(t == 0 for t in plan.temperature)
        if not ctx.greedy:
            ctx.temperature = device(plan.temperature, torch.float32)
            ctx.top_p, ctx.top_k = device(plan.top_p, torch.float32), device(plan.top_k, torch.int32)
        ctx.cpu_sampled = torch.empty(len(plan.sample_slots), dtype=torch.int64, pin_memory=True)
        ctx.tokens, ctx.sources = device(plan.tokens), device(plan.sources)
        ctx.positions = device(plan.positions, torch.int32)
        ctx.sample_rows = device(plan.sample_rows)
        group = plan.cache_groups[0]
        ctx.write_rows = device(group.writes, torch.int64)
        # 每个 token 只能看到自己位置及之前的历史。
        ctx.visible = (torch.zeros_like(ctx.positions), (ctx.positions + 1).to(torch.int32))
        ctx.slot_tables = self.slot_table(group, plan)
        ctx.qo_indptr = plan.qo_indptr
        return ctx

    def map_slots(self, ctx, slot_indices, slot_lens):
        # 稀疏索引是历史位置，需要按所属请求回映成物理槽位。
        qo = ctx.qo_indptr
        mapped = torch.full_like(slot_indices, -1)
        for r in range(len(qo) - 1):
            rows = slice(qo[r], qo[r + 1])
            table = ctx.slot_tables[r]
            picked = slot_indices[rows]
            valid = picked >= 0
            clipped = picked.clamp(min=0, max=table.numel() - 1)
            mapped[rows] = torch.where(valid, table[clipped], picked)
        return mapped

    def run_layers(self, ctx, tokens):
        # 把模型前向拆成可见单元：先算位置与写入行，再交给模型。
        model = self.model
        kinds = Glm53Model.layer_kinds(model.config)
        x = model.embed(tokens)
        full, slots, lens = 0, None, None
        for i, layer in enumerate(model.layers):
            h = model.norm(x, layer.input_norm)
            q_lora = model.q_lora_of(layer, h)
            if kinds[i] == "full":
                logits = model.indexer(layer, h, q_lora, ctx.positions, self.index_k[full],
                                       self.index_scale[full], ctx.write_rows, ctx.visible)
                raw, lens = model.topk_slots(logits, ctx.visible, model.config["index_topk"])
                slots = self.map_slots(ctx, raw, lens)
                full += 1
            attn = model.mla(layer, h, q_lora, ctx.positions, self.latent[i],
                             ctx.write_rows, slots, lens)
            x = x + attn
            h2 = model.norm(x, layer.post_norm)
            x = x + (model.dense_mlp(layer, h2)
                     if i < model.config["first_k_dense_replace"] else model.moe(layer, h2))
        return x

    @torch.inference_mode()
    def forward(self, plan):
        with torch.cuda.stream(self.stream):
            ctx = self.prepare_context(plan)
            tokens = torch.where(ctx.tokens < 0, self.last_sampled_tokens[ctx.sources], ctx.tokens)
            hidden = self.run_layers(ctx, tokens)
            if len(plan.sample_rows):
                normed = self.model.norm(hidden[ctx.sample_rows], self.model.final_norm)
                ctx.logits = self.model.lm_head_logits(normed)
            else:
                ctx.logits = torch.empty((0, self.config["model_config"]["vocab_size"]),
                                         device="cuda", dtype=torch.float32)
        return ctx

    @torch.inference_mode()
    def sample(self, ctx):
        with torch.cuda.stream(self.stream):
            if ctx.plan.sample_slots:
                if self.rank == 0:
                    sampled = (ctx.logits.argmax(-1) if ctx.greedy else
                               sample(ctx.logits, ctx.temperature, ctx.top_p, ctx.top_k))
                else:
                    sampled = torch.empty(len(ctx.plan.sample_slots), device="cuda",
                                          dtype=torch.int64)
                self.commit_sampled(ctx, sampled)
                ctx.cpu_sampled.copy_(sampled, non_blocking=True)
            del ctx.logits
            ctx.done.record()

    def commit_sampled(self, ctx, sampled):
        if self.world > 1:
            dist.broadcast(sampled, src=0, group=self.group)
        self.last_sampled_tokens.index_copy_(0, ctx.sample_slots, sampled)

    def wait_result(self, ctx, read=True):
        ctx.done.synchronize()
        return ctx.cpu_sampled.tolist() if read else None

    def close(self):
        self.stream.synchronize()
        if self.weight_lease is not None:
            del self.model
            self.weight_lease.close()
            self.weight_lease = None
