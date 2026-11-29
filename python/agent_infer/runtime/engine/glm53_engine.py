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
        # 支持由 profiler 派生 Engine 直接构造；rank_worker 已绑定时此处幂等。
        torch.cuda.set_device(rank)
        self.start_layer = config.get("start_layer", 0)
        self.end_layer = config.get("end_layer", config["model_config"]["num_hidden_layers"])
        self.decode_graphs = {}
        assert 0 <= self.start_layer < self.end_layer <= config["model_config"]["num_hidden_layers"]
        dcp_size = config.get("dcp_size", 1)
        self.dcp = None
        if dcp_size > 1:
            from agent_infer.runtime.parallel import DcpPartition

            assert dcp_size == world, (
                f"DCP 与实例内 TP 组重合，要求 dcp_size({dcp_size}) == TP({world})")
            assert config["page_size"] % dcp_size == 0, "公共槽位 token 交错要求 page_size 可被 DCP 整除"
            self.dcp = DcpPartition(dcp_size, rank,
                                    config["model_config"]["num_attention_heads"] // world,
                                    group)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.weight_lease = None
        with torch.cuda.stream(self.stream):
            model_config = config["model_config"]
            if address := os.environ.get("DEVICE_WEIGHT_CACHE_SOCKET"):
                from agent_infer.runtime.weight_cache import deployment_key
                from agent_infer.utils.weight_cache.device_weight_cache.client import Lease

                key = deployment_key(self.model_type, model_config, world, self.start_layer,
                                    self.end_layer)
                self.weight_lease = Lease(address, key, rank)
                self.model = self.model_type(model_config, rank, world, group,
                                             weights=self.weight_lease.weights, dcp=self.dcp,
                                             start_layer=self.start_layer,
                                             end_layer=self.end_layer)
            else:
                self.model = self.build_model(model_config, rank, world, group)
            if self.dcp is not None:
                assert self.model.dcp == self.dcp, "model 初始化必须收到同一个 DcpPartition"
                if model_config.get("dcp_replicate_q_proj", False):
                    assert self.model.q_replicated, "q replication 配置已开启，但模型未安装 full-head 权重"
            self.model.start_layer = self.start_layer
            self.model.end_layer = self.end_layer
            self.cache_groups = self.model_type.cache_groups(config, world)
            self.cache_pool = build_pool(config, self.cache_groups)
            self.cache_pool.allocate()
            self.bind_cache()
            self.last_sampled_tokens = torch.zeros(config["max_requests"], device="cuda",
                                                   dtype=torch.int64)
        self.stream.synchronize()
        # 权重加载/反量化产生的临时块会被 caching allocator 保留：本机实测
        # allocated≈115GiB、reserved≈140GiB，c8 的工作区就只剩 2GiB 可用。
        # 初始化完成后显式归还这些已释放块，SGLang/vLLM 同样在加载后释放。
        torch.cuda.empty_cache()
        if config.get("decode_cuda_graph", False):
            self.capture_decode_graphs()

    def capture_decode_graphs(self):
        from .glm53_decode_graph import CaptureProfile, Glm53DecodeGraph

        assert self.config.get("pending_limit", 1) == 1, "GLM graph 目前限定 pending_limit=1"
        quota = self.config.get("decode_graph_quota")
        assert quota is not None and quota > 0, "GLM graph 必须显式配置 decode_graph_quota"
        assert quota % self.config["page_size"] == 0, "graph quota 必须按缓存页对齐"
        sizes = self.config.get("decode_graph_batch_sizes",
                                range(1, self.config["max_batch_size"] + 1))
        assert sizes, "启用 graph 时 batch size 列表不能为空"
        with torch.cuda.stream(self.stream):
            for size in sizes:
                # 这里必须使用 engine 的提交流，保证预捕 buffers、capture 和 replay
                # 的写入顺序与后续实际 plan 完全一致。
                profile = CaptureProfile("single", size=size, quota=quota)
                graph = Glm53DecodeGraph(self, profile)
                graph.capture()
                self.decode_graphs[size] = graph
        self.stream.synchronize()
        if self.rank == 0:
            fa3_decode = (os.environ.get("GLM53_FA3_DSA_DECODE") == "1"
                          and self.dcp is not None)
            sparse = ("fa3_decode" if fa3_decode else
                      "flashmla" if os.environ.get("GLM53_FLASHMLA") == "1" else "default")
            print(f"GLM decode graph captured sizes={list(self.decode_graphs)} quota={quota} "
                  f"sparse={sparse}", flush=True)

    def decode_graph_for(self, plan):
        if self.decode_graphs and all(t < 0 for t in plan.tokens):
            return self.decode_graphs.get(len(plan.tokens))
        return None

    def build_model(self, model_config, rank, world, group):
        # 单独成方法，便于用合成权重替换真实 checkpoint 做快速验证。
        return self.model_type(model_config, rank, world, group,
                               start_layer=self.start_layer, end_layer=self.end_layer,
                               dcp=self.dcp)

    def bind_cache(self):
        from agent_infer.runtime.cache import TokenMajorGmemPool

        model = self.config["model_config"]
        layers = model["num_hidden_layers"]
        kinds = Glm53Model.layer_kinds(model)
        # 只有 token-major 池的视图是 [槽位数, 维度]；其它布局下槽位与行号不一致。
        assert isinstance(self.cache_pool, TokenMajorGmemPool), "GLM-5.3 需要 token_major 缓存池"
        # 槽位即行号，无需再做页内换算。
        # MTP 层（层号 = num_hidden_layers）自带独立 indexer，在缓存组里多占一份
        # latent 与 index-K/scale，必须一起绑定，否则 MTP 会去读写主层 0 的缓存。
        mtp = 1 if model.get("mtp_layers", 0) > 0 else 0
        self.latent = tuple(self.cache_pool.view(0, f"{i}.latent")
                            for i in range(layers + mtp))
        full_entries = [i for i, kind in enumerate(kinds) if kind == "full"]
        if mtp:
            full_entries.append(layers)
        self.index_k = tuple(self.cache_pool.view(0, f"{i}.index_k") for i in full_entries)
        self.index_scale = tuple(self.cache_pool.view(0, f"{i}.index_scale")
                                 for i in full_entries)
        if os.environ.get("GLM53_PAGED_MQA") == "1":
            # DeepGEMM paged MQA 需要 page-major 的 [K|scale] 联合缓冲；现有
            # index_k/index_scale 继续服务 prefill dense 路径与回退。
            page = page_size_of(self.config)
            dim = model["index_head_dim"]
            device = self.index_k[0].device
            self.model._paged_page = page
            self.model._paged_page_bytes = page * (dim + 4)
            self.model._paged_dim_arange = torch.arange(dim, device=device)
            self.model._paged_scale_arange = torch.arange(4, device=device)
            self.model._paged_num_sms = torch.cuda.get_device_properties(
                device).multi_processor_count
            self.model.index_kv = tuple(
                torch.zeros((view.shape[0] // page, page * (dim + 4)),
                            dtype=torch.uint8, device=device)
                for view in self.index_k)
            if self.rank == 0:
                mir = sum(view.nbytes for view in self.model.index_kv) / 2 ** 20
                print(f"GLM paged MQA buffer pages={page} layers={len(self.index_k)} "
                      f"bytes={mir:.1f}MiB", flush=True)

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
        ctx = SimpleNamespace(plan=plan, host=[], done=torch.cuda.Event())
        # SGLang 在 DSA extend 也走 DCP：复制 full-head Q 后，每个 rank 处理本地
        # KV，再合并 LSE。没有 q replication 时只保留原来的单行 decode 路径，
        # 避免多行 prefill 再做两次大幅 Q all-gather。
        spans = [b - a for a, b in zip(plan.qo_indptr, plan.qo_indptr[1:])]
        model_config = self.config["model_config"]
        dcp_extend = (model_config.get("dcp_replicate_q_proj", False)
                      and model_config.get("dcp_extend", False))
        ctx.dcp_decode = self.dcp is not None and bool(spans) and (
            all(s == 1 for s in spans) or dcp_extend)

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
            # Graph 自身的静态输入只喂模型；真实 plan、采样参数与 pinned 结果
            # 生命周期仍归本 ctx，采样永不进入图。
            graph.prepare(plan)
            for name in ("tokens", "sources", "positions", "write_rows", "sample_rows",
                         "pack_slots", "ks", "ke"):
                setattr(ctx, name, getattr(graph, name))
            ctx.dcp_decode = graph._ctx.dcp_decode
            return ctx
        ctx.tokens, ctx.sources = device(plan.tokens), device(plan.sources)
        ctx.positions = device(plan.positions, torch.int32)
        ctx.sample_rows = device(plan.sample_rows)
        group = plan.cache_groups[0]
        ctx.write_rows = device(group.writes, torch.int64)
        self.fill_visible(ctx, group, plan)
        return ctx

    def fill_visible(self, ctx, group, plan):
        # pack_slots：本次可见历史的物理槽位，按请求顺序拼接。
        # ks/ke：每个 token 在该紧凑缓冲中的可见窗口，ke 含当前 token。
        tables = self.slot_table(group, plan)
        qo = self._as_list(plan.qo_indptr)
        starts, request_of = [], []
        for r, table in enumerate(tables):
            starts.append(sum(t.numel() for t in tables[:r]))
            request_of.extend([r] * (qo[r + 1] - qo[r]))
        # MQA 可以按请求取自己的物理列区间；这些是主机计划元数据，
        # 每一层无需再读回设备端 visible 数组决定分组。
        total = sum(t.numel() for t in tables)
        ctx.request_indptr = qo
        ctx.pack_starts = starts + [total]
        ctx.pack_slots = (torch.cat(tables).to("cuda", non_blocking=True)
                          if total else torch.zeros(0, dtype=torch.int32, device="cuda"))
        request = torch.tensor(request_of, dtype=torch.int64)
        ctx.ks = (torch.tensor(starts, dtype=torch.int32)[request]).to("cuda", non_blocking=True)
        ctx.ke = ctx.ks + ctx.positions + 1
        # 可见窗口上界是内部不变式；性能前向不能为校验它而 GPU→CPU 同步。
        if os.environ.get("GLM53_TRACE"):
            assert int(ctx.ke.max()) <= ctx.pack_slots.numel(), (
                f"可见窗口 {int(ctx.ke.max())} 超出紧凑缓冲 {ctx.pack_slots.numel()}")

    @torch.inference_mode()
    def forward(self, plan):
        with torch.cuda.stream(self.stream):
            graph = self.decode_graph_for(plan)
            ctx = self.prepare_context(plan, graph)
            if graph is not None:
                ctx.logits = graph.replay()
            else:
                tokens = torch.where(ctx.tokens < 0,
                                     self.last_sampled_tokens[ctx.sources], ctx.tokens)
                # 层循环只在模型里保留一份，Engine 只负责缓存绑定与上下文构造。
                ctx.logits = self.model.forward(tokens, ctx, self.latent, self.index_k,
                                                self.index_scale)
        return ctx

    @torch.inference_mode()
    def forward_pp(self, plan, hidden=None, carry=(None, None, 0)):
        # PP 段只执行自己的层区间；头段返回 hidden 与 top-k carry，尾段做 LM head。
        producer = torch.cuda.current_stream()
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(producer)
            graph = self.decode_graph_for(plan) if hidden is None else None
            ctx = self.prepare_context(plan, graph)
            if graph is not None:
                ctx.logits = graph.replay()
                ctx.done.record()
                return ctx, carry
            tokens = torch.where(ctx.tokens < 0,
                                 self.last_sampled_tokens[ctx.sources], ctx.tokens)
            x = (self.model.embed(tokens) if hidden is None else hidden)
            x, carry = self.model.forward_layers(
                x, ctx, self.latent, self.index_k, self.index_scale,
                self.start_layer, self.end_layer, carry)
            if self.end_layer >= self.config["model_config"]["num_hidden_layers"]:
                rows = ctx.sample_rows
                if rows.numel():
                    ctx.logits = self.model.lm_head_logits(
                        self.model.norm(x[rows], self.model.final_norm))
                else:
                    ctx.logits = torch.empty((0, self.config["model_config"]["vocab_size"]),
                                             device="cuda", dtype=torch.float32)
            else:
                ctx.hidden = x
            ctx.done.record()
        return ctx, carry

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
            dist.broadcast(sampled, group_src=0, group=self.group)
        self.last_sampled_tokens.index_copy_(0, ctx.sample_slots, sampled)

    def wait_result(self, ctx, read=True):
        ctx.done.synchronize()
        return ctx.cpu_sampled.tolist() if read else None

    def close(self):
        self.stream.synchronize()
        for graph in self.decode_graphs.values():
            graph.close()
        self.decode_graphs.clear()
        if self.weight_lease is not None:
            del self.model
            self.weight_lease.close()
            self.weight_lease = None
