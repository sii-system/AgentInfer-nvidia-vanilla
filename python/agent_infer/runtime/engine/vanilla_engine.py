import os
from types import SimpleNamespace

import flashinfer
import torch
import torch.distributed as dist

from agent_infer.kernels.sampling import sample
from agent_infer.models.vanilla_model import VanillaModel
from agent_infer.runtime.cache import build_pool
from .base import Engine
from .decode_graph import DecodeGraph


class VanillaEngine(Engine):
    model_type = VanillaModel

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
                self.model = self.model_type(model_config, rank, world, group, weights=self.weight_lease.weights)
            else:
                self.model = self.model_type(model_config, rank, world, group)
            self.cache_groups = self.model_type.cache_groups(config, world)
            self.workspace = torch.empty(config.get("attention_workspace_mib", 32) * 1024 ** 2,
                                         device="cuda", dtype=torch.uint8)
            self.attention = [flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace, "NHD", backend="fa2")
                              for _ in self.cache_groups]
            self.planning_done = [torch.cuda.Event() for _ in self.cache_groups]
            for event in self.planning_done:
                event.record()
            self.last_sampled_tokens = torch.zeros(config["max_requests"], device="cuda", dtype=torch.int64)
            tp_group = (group if group is not None else dist.group.WORLD) if world > 1 else None
            self.cache_pool = build_pool(config, self.cache_groups, tp_group=tp_group)
            self.cache_pool.allocate()
            self.bind_cache()
            self.decode_graphs = {}
            if config.get("decode_cuda_graph", True):
                for size in range(1, config["max_batch_size"] + 1):
                    graph = DecodeGraph(size, self)
                    graph.capture()
                    self.decode_graphs[size] = graph
        self.stream.synchronize()

    def bind_cache(self):
        count = self.config["model_config"]["num_hidden_layers"]
        self.key_cache = tuple(self.cache_pool.view(0, f"{i}.key") for i in range(count))
        self.value_cache = tuple(self.cache_pool.view(0, f"{i}.value") for i in range(count))

    def prepare_context(self, plan, graph=None):
        ctx = SimpleNamespace(plan=plan, host=[], cache_groups=[], done=torch.cuda.Event())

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
        if graph is not None:
            graph.prepare(plan, host)
            return ctx
        ctx.tokens, ctx.sources = device(plan.tokens), device(plan.sources)
        ctx.positions = device(plan.positions, torch.int32)
        ctx.sample_rows = device(plan.sample_rows)
        c = self.config["model_config"]
        for group, spec, attention, done in zip(plan.cache_groups, self.cache_groups, self.attention, self.planning_done, strict=True):
            # wrapper 复用 pinned staging，等待的只是上一轮 metadata 传输。
            done.synchronize()
            attention.plan(host(plan.qo_indptr, torch.int32), host(group.indptr, torch.int32),
                           host(group.indices, torch.int32), host(group.last_page_len, torch.int32),
                           self.model.q_heads, self.model.kv_heads, c["head_dim"], spec.block_tokens,
                           causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, non_blocking=True)
            done.record()
            ctx.cache_groups.append(SimpleNamespace(writes=device(group.writes), attention=attention))
        return ctx

    @torch.inference_mode()
    def forward(self, plan):
        with torch.cuda.stream(self.stream):
            graph = self.decode_graphs[len(plan.tokens)] if self.decode_graphs and all(t < 0 for t in plan.tokens) else None
            ctx = self.prepare_context(plan, graph)
            if graph is not None:
                ctx.logits = graph.replay()
            else:
                # 按流序读取上一轮 sample 写入的 token，CPU 无需先取回该结果。
                tokens = torch.where(ctx.tokens < 0, self.last_sampled_tokens[ctx.sources], ctx.tokens)
                ctx.logits = self.model.forward(tokens, ctx, self.key_cache, self.value_cache)
        return ctx

    @torch.inference_mode()
    def sample(self, ctx):
        with torch.cuda.stream(self.stream):
            if ctx.plan.sample_slots:
                if self.rank == 0:
                    sampled = (ctx.logits.argmax(-1) if ctx.greedy else
                               sample(ctx.logits, ctx.temperature, ctx.top_p, ctx.top_k))
                else:
                    sampled = torch.empty(len(ctx.plan.sample_slots), device="cuda", dtype=torch.int64)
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
        for graph in self.decode_graphs.values():
            graph.graph.reset()
        self.decode_graphs.clear()
        if self.weight_lease is not None:
            del self.model
            self.weight_lease.close()
            self.weight_lease = None


class TraceReplayEngine(VanillaEngine):
    def __init__(self, config, rank=0, world=1, group=None):
        from .trace_replay import TraceReplay

        super().__init__(config, rank, world, group)
        self.replay = TraceReplay(config, self.last_sampled_tokens) if rank == 0 else None

    def commit_sampled(self, ctx, sampled):
        if self.replay is None:
            super().commit_sampled(ctx, sampled)
        else:
            self.replay.commit(ctx.sample_slots, sampled, self.last_sampled_tokens)
            if self.world > 1:
                dist.broadcast(sampled, src=0, group=self.group)

    def close(self):
        super().close()
        if self.replay is not None:
            self.replay.close()
