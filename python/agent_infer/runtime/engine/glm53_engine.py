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
        # 把运行时的后端选择带进模型配置；配置文件可在目标拓扑固定启用 FA3，
        # 环境变量仍保留为显式实验开关。
        self.config["model_config"].setdefault(
            "fa3_dsa_decode", bool(config.get("fa3_dsa_decode", False)))
        # 第一版服务闭环只接 SGLang 的 single-step MTP/top-k=1：
        # 每轮 target verify 最多接受一个草稿 token、再产出一个 target token。
        self.speculative_width = config.get("speculative_width", 1)
        assert self.speculative_width in (1, 2), "当前只支持 speculative_width=1 或 MTP top-k=1 的 2"
        if self.speculative_width == 2:
            assert config["model_config"].get("mtp_layers", 0) > 0, \
                "speculative_width=2 要求 checkpoint 提供 MTP 层"
            if config.get("decode_cuda_graph", False):
                assert config.get("decode_graph_speculative_width") == 2, \
                    "MTP graph 必须显式声明 decode_graph_speculative_width=2"
                assert config.get("pp_size", 1) == 2, \
                    "MTP decode graph 当前只支持 PP2 两段图"
                assert config.get("fa3_dsa_decode", False) and config.get("dcp_size", 1) > 1, \
                    "MTP graph 必须走 FA3+DCP 固定形状 sparse MLA"
                sizes = config.get("decode_graph_batch_sizes",
                                   [config["max_batch_size"]])
                if any(int(size) > 1 for size in sizes):
                    assert os.environ.get("GLM53_PP_GRAPH_ALLOW_MULTI") == "1", (
                        "MTP PP 图多请求桶仍会在真实并发下卡住（c16 1/16 后超时）；"
                        "只有显式 GLM53_PP_GRAPH_ALLOW_MULTI=1 才允许实验")
            assert os.environ.get("GLM53_FLASHMLA", "0") == "0", (
                "PP2+TP4+DCP4+MTP 必须显式设置 GLM53_FLASHMLA=0："
                "FlashMLA verify 当前未达到同拓扑 greedy 对照")
        if os.environ.get("GLM53_EAGER_PAGED_MQA") == "1":
            # eager 页表每步从动态 ks/ke 建 plan，含主机同步，不能进入 CUDA graph。
            # 在引擎构造时直接拒绝，避免 graph warmup 后才懒分配、捕获到空页表。
            assert not config.get("decode_cuda_graph", False), (
                "GLM53_EAGER_PAGED_MQA=1 不能与 decode_cuda_graph 同时开启")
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
            self.last_draft_tokens = torch.zeros(
                (config["max_requests"], self.speculative_width - 1),
                device="cuda", dtype=torch.int64)
            self.last_draft_logits = [None] * config["max_requests"]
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
            if self.speculative_width == 2:
                mode = ("pp_head" if self.start_layer == 0
                        else "pp_tail")
                for requests in sizes:
                    profile = CaptureProfile(
                        mode, size=2 * requests, quota=quota, width=2, boundary=True)
                    graph = Glm53DecodeGraph(self, profile)
                    graph.capture()
                    self.decode_graphs[(mode, int(requests))] = graph
            else:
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

    def decode_graph_for(self, plan, mode=None):
        if not self.decode_graphs or not all(t < 0 for t in plan.tokens):
            return None
        if self.speculative_width > 1:
            if mode is None:
                return None
            widths = list(getattr(plan, "speculative_widths", []))
            requests = len(plan.sample_slots)
            # width=1 是首 token / 额度尾步，shape 不是 2 行/请求；必须回 eager。
            if widths != [self.speculative_width] * requests:
                return None
            return self.decode_graphs.get((mode, requests))
        return self.decode_graphs.get(len(plan.tokens))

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
        # 与 SGLang target_verify 一致：链式草稿的验证批宽度虽大于 1，
        # 仍须沿 DCP owned KV 分片并用 LSE 合并，不能误走逐位 head 近似。
        if self.speculative_width > 1 and plan.tokens and all(t < 0 for t in plan.tokens):
            ctx.dcp_decode = self.dcp is not None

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
        ctx.speculative_widths = list(getattr(plan, "speculative_widths", []))
        ctx.is_target_verify = (self.speculative_width > 1 and bool(plan.tokens)
                                and all(token < 0 for token in plan.tokens)
                                and any(width > 1 for width in ctx.speculative_widths))
        if ctx.speculative_widths:
            assert self.speculative_width > 1, "MTP 计划必须有对应的引擎"
            assert len(ctx.speculative_widths) == len(plan.sample_slots)
        ctx.cpu_sampled = torch.empty(sum(ctx.speculative_widths) if ctx.speculative_widths
                                      else len(plan.sample_slots), dtype=torch.int64, pin_memory=True)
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
        # 与真实权重 MTP 检查一致：RoPE 的 positions 为 int64；虽用于可见窗口的
        # ke 必须下转 int32，但不能反过来把多行 target_verify 的位置也截成 int32。
        ctx.positions = device(plan.positions, torch.int64)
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
        ctx.ke = (ctx.ks + ctx.positions + 1).to(torch.int32)
        # 可见窗口上界是内部不变式；性能前向不能为校验它而 GPU→CPU 同步。
        if os.environ.get("GLM53_TRACE"):
            assert int(ctx.ke.max()) <= ctx.pack_slots.numel(), (
                f"可见窗口 {int(ctx.ke.max())} 超出紧凑缓冲 {ctx.pack_slots.numel()}")

    def replace_tokens(self, ctx):
        # 主 token 沿用最近一个接受的 token；下一轮加入的是上一轮 MTP 的草稿。
        tokens = torch.where(ctx.tokens < 0,
                             self.last_sampled_tokens[ctx.sources], ctx.tokens)
        widths = ctx.speculative_widths
        if self.speculative_width <= 1 or not widths:
            return tokens
        # 多请求一次 scatter：每个 width>1 请求的第 2..width 行填入上一轮草稿。
        # 行号来自主机 plan.sample_rows，不读设备端 sample_rows，避免同步。
        rows, slots, cols = [], [], []
        offset = 0
        for slot, width in zip(ctx.plan.sample_slots, widths):
            for j in range(1, width):
                rows.append(ctx.plan.sample_rows[offset + j])
                slots.append(slot)
                cols.append(j - 1)
            offset += width
        if rows:
            device = tokens.device
            row_t = torch.tensor(rows, dtype=torch.int64, device=device)
            slot_t = torch.tensor(slots, dtype=torch.int64, device=device)
            col_t = torch.tensor(cols, dtype=torch.int64, device=device)
            tokens[row_t] = self.last_draft_tokens[slot_t, col_t]
        return tokens

    @staticmethod
    def next_tokens_from_spec(plan, sampled):
        # PP 头段只接收尾段的打包采样；它必须把「最后接受的 token」喂回
        # 下一轮，而不是把宽度 2 的中间草稿错当成主 token。
        next_tokens = []
        offset = 0
        for width in plan.speculative_widths:
            accepted = [token for token in sampled[offset:offset + width] if token >= 0]
            assert accepted, "MTP 验证至少产出首 token"
            next_tokens.append(accepted[-1])
            offset += width
        return next_tokens

    def _draft_context(self, ctx, row):
        # 单行草稿上下文；与批量化路径共用同一套页表回映，避免两处漂移。
        # 主模型最后一行 hidden 属于 p，新采样 token 属于 p+1；RoPE/latent/index
        # 都写在 p+1，调度器只为下一次验证保留该 slack 页。
        from agent_infer.runtime.engine.glm53_mtp_batch import draft_metadata

        row_t = torch.tensor([row], dtype=torch.int64, device=ctx.positions.device)
        positions_draft, ks_draft, ke_draft, write_rows = draft_metadata(
            ctx.positions, ctx.ks, ctx.pack_slots, row_t)
        values = dict(vars(ctx))
        values.update(
            positions=positions_draft,
            write_rows=write_rows,
            ks=ks_draft,
            ke=ke_draft,
            sample_rows=torch.zeros(1, dtype=torch.int64, device=ctx.positions.device),
            plan=SimpleNamespace(sample_rows=[0]),
            # index_topk_for_context 会按 prompt 的行分组；MTP draft 只有一行，
            # 必须显式恢复单行元数据，不能沿用大 prompt 的 request_indptr。
            request_indptr=(0, 1),
            pack_starts=(0, ctx.pack_slots.shape[0]),
            dcp_decode=self.dcp is not None)
        return SimpleNamespace(**values)

    def _prime_mtp(self, ctx, row):
        # 找到该行属于哪个 request q 区间；同一行只会在它的最后一个 prompt token
        # 上调用一次，不能在普通 chunk 中间提前预热。
        end = row + 1
        start = max(i for i in range(len(ctx.plan.qo_indptr))
                    if ctx.plan.qo_indptr[i] < end)
        begin = ctx.plan.qo_indptr[start]
        if end - begin < 2 or any(token < 0 for token in ctx.plan.tokens[begin:end]):
            return
        values = dict(vars(ctx))
        values.update(
            positions=ctx.positions[begin:end],
            write_rows=ctx.write_rows[begin:end],
            # 多请求 prefill 时，mtp_prime 只执行当前请求的 N-1 行；
            # 可见窗口也必须同域切分，不能沿用整个 batch 的 ks/ke。
            ks=ctx.ks[begin:end], ke=ctx.ke[begin:end],
            plan=SimpleNamespace(sample_rows=[]))
        prime_ctx = SimpleNamespace(**values)
        self.model.mtp_prime(ctx.hidden[begin:end], ctx.tokens[begin:end], prime_ctx,
                             self.latent, self.index_k, self.index_scale)

    def draft_tokens_for_pp(self, ctx):
        if self.speculative_width <= 1:
            return []
        # PP 头段下一轮要用的是本次 MTP 新生成的候选，而不是刚接受的草稿。
        # 头段只接收采样结果，绝不能让它自己的初始值继续参与下一步 embedding。
        # 调用约定：在 wait_result(ctx) 之后读取，不能在这里重新触发事件同步，
        # 否则某些 PP 关闭路径会把正在清理的事件再等一遍。
        return self.last_draft_tokens[ctx.sample_slots].tolist()

    @torch.inference_mode()
    def _sample_spec(self, ctx):
        from agent_infer.kernels.speculative_sampling import rejection_sample, sample_step
        from agent_infer.runtime.engine.glm53_mtp_batch import (
            accepted_rows, draft_context, draft_metadata, needs_draft_mask, row_offsets)

        assert self.model.mtp_layer is not None, "MTP 尾段没有加载草稿层"
        widths = ctx.speculative_widths
        slots = ctx.plan.sample_slots
        if len(widths) != len(slots):
            raise ValueError("MTP 计划缺少逐请求验证宽度，不能静默退化为 token 退休")
        count = len(widths)
        offsets = row_offsets(widths)
        total = offsets[-1]
        device = ctx.logits.device
        sample_rows = ctx.sample_rows
        temperatures = ctx.plan.temperature
        eos_ids = self.config["model_config"]["eos_token_id"]

        # 一次构造 packed 采样结果、每请求接受数与下一 token；不再逐 token 取标量。
        sampled = torch.full((total,), -1, dtype=torch.int64, device=device)
        lengths_all = torch.ones(count, dtype=torch.int64, device=device)
        next_tensor = torch.empty(count, dtype=torch.int64, device=device)

        def packed_positions(requests, width):
            return [offsets[i] + j for i in requests for j in range(width)]

        def req_index(requests):
            return torch.tensor(requests, dtype=torch.int64, device=device)

        def slot_index(requests):
            return torch.tensor([slots[i] for i in requests], dtype=torch.int64, device=device)

        width1 = [i for i, w in enumerate(widths) if w == 1]
        width2 = [i for i, w in enumerate(widths) if w == 2]
        if len(width1) + len(width2) != count:
            raise ValueError(f"单步 MTP 只支持宽度 1/2: {widths}")
        w1_greedy = [i for i in width1 if temperatures[i] == 0]
        w1_sample = [i for i in width1 if temperatures[i] != 0]
        w2_greedy = [i for i in width2 if temperatures[i] == 0]
        w2_sample = [i for i in width2 if temperatures[i] != 0]

        # --- 宽度 1：纯 decode，无草稿可验证 ---
        if w1_greedy:
            pos = torch.tensor(packed_positions(w1_greedy, 1), dtype=torch.int64, device=device)
            token = ctx.logits.index_select(0, pos).argmax(-1)
            sampled[pos] = token
            next_tensor[req_index(w1_greedy)] = token
        if w1_sample:
            pos = torch.tensor(packed_positions(w1_sample, 1), dtype=torch.int64, device=device)
            logits = ctx.logits.index_select(0, pos)
            if self.rank == 0:
                temp = torch.tensor([temperatures[i] for i in w1_sample],
                                    dtype=torch.float32, device=device)
                # 宽度 1 也必须保留请求自己的 nucleus 截断；只传温度会把
                # top_p<1/top_k>0 静默当成无截断，改变目标分布。
                top_p = torch.tensor([ctx.plan.top_p[i] for i in w1_sample],
                                     dtype=torch.float32, device=device)
                top_k = torch.tensor([ctx.plan.top_k[i] for i in w1_sample],
                                     dtype=torch.int32, device=device)
                token = sample(logits, temp, top_p, top_k)
            else:
                # 非 0 rank 的 token 只是占位；next 由 commit_sampled 广播覆盖，
                # sampled 仅 rank0 的结果会回传 HTTP。
                token = torch.zeros(len(w1_sample), dtype=torch.int64, device=device)
            sampled[pos] = token
            next_tensor[req_index(w1_sample)] = token

        # --- 宽度 2 greedy：argmax 前缀接受，一次 Triton 收尾 ---
        if w2_greedy:
            pos = torch.tensor(packed_positions(w2_greedy, 2), dtype=torch.int64, device=device)
            logits = ctx.logits.index_select(0, pos).view(len(w2_greedy), 2, -1)
            draft_ids = self.last_draft_tokens[slot_index(w2_greedy), :1].to(torch.int64)
            step = sample_step(logits, draft_ids=draft_ids)
            sampled[pos] = step.tokens.reshape(-1)
            lengths_all[req_index(w2_greedy)] = step.lengths.to(torch.int64)
            next_tensor[req_index(w2_greedy)] = step.next_tokens

        # --- 宽度 2 温度采样：chain rejection sampling，逐请求语义不变 ---
        if w2_sample:
            for i in w2_sample:
                top_p, top_k = ctx.plan.top_p[i], ctx.plan.top_k[i]
                assert top_k in (0, ctx.logits.shape[-1]) and top_p >= 1.0, (
                    "MTP rejection sampling 当前要求 top_k=0、top_p=1，不能静默改变目标分布")
                assert self.last_draft_logits[slots[i]] is not None, (
                    "首次 MTP verify 之前必须先从 prompt 最后一个 hidden 生成草稿")
            pos = torch.tensor(packed_positions(w2_sample, 2), dtype=torch.int64, device=device)
            logits = ctx.logits.index_select(0, pos).view(len(w2_sample), 2, -1)
            temp = torch.tensor([temperatures[i] for i in w2_sample],
                                dtype=torch.float32, device=device).clamp_min(1e-5)
            draft_logits = torch.stack(
                [self.last_draft_logits[slots[i]][:widths[i] - 1] for i in w2_sample])
            draft_ids = torch.stack(
                [self.last_draft_tokens[slots[i], :widths[i] - 1] for i in w2_sample])
            if self.rank == 0:
                target_probs = torch.softmax(logits / temp.view(-1, 1, 1), -1)
                draft_probs = torch.softmax(draft_logits / temp.view(-1, 1, 1), -1)
                result = rejection_sample(draft_ids, target_probs, draft_probs)
                # FlashInfer 的 chain API 返回 int32；广播前统一成 int64 接收布局。
                tokens = result.tokens.to(torch.int64)
                lengths = result.lengths.to(torch.int64)
                nexts = result.next_tokens.to(torch.int64)
            else:
                tokens = torch.full((len(w2_sample), 2), -1, dtype=torch.int64, device=device)
                lengths = torch.ones(len(w2_sample), dtype=torch.int64, device=device)
                nexts = torch.zeros(len(w2_sample), dtype=torch.int64, device=device)
            if self.world > 1:
                # 接受数决定回滚行与是否需要草稿，必须让所有 rank 一致；next 由
                # 随后的 commit_sampled 广播，tokens 只 rank0 回传 HTTP。
                dist.broadcast(lengths, group_src=0, group=self.group)
            sampled[pos] = tokens.reshape(-1)
            lengths_all[req_index(w2_sample)] = lengths
            next_tensor[req_index(w2_sample)] = nexts

        # 接受 token 的真实行号：全程设备端 gather，不读回主机。
        rows_accepted = accepted_rows(offsets, lengths_all, sample_rows)

        ctx.pending_sampled = sampled
        self.commit_sampled(ctx, next_tensor)

        # 唯一的 host 同步：只搬 count 个 bool，决定哪些请求还要写 p+1。
        need = needs_draft_mask(next_tensor, lengths_all, widths,
                                getattr(ctx.plan, "sample_max_reached", [False] * count),
                                eos_ids)
        need_list = need.tolist()
        need_requests = [i for i in range(count) if need_list[i]]

        if need_requests:
            need_index = req_index(need_requests)
            rows_need = rows_accepted.index_select(0, need_index)
            is_decode = bool(ctx.plan.tokens) and all(t < 0 for t in ctx.plan.tokens)
            if not is_decode:
                # 只有含 prompt 的批次需要预热 MTP 历史；纯 decode 的 _prime_mtp
                # 是 no-op，这里用主机 sample_rows 取行号，避免为预热读回设备标量。
                for i in need_requests:
                    self._prime_mtp(ctx, int(ctx.plan.sample_rows[offsets[i]]))
            positions_draft, ks_draft, ke_draft, write_rows = draft_metadata(
                ctx.positions, ctx.ks, ctx.pack_slots, rows_need)
            if os.environ.get("GLM53_TRACE"):
                slot_index_draft = ks_draft.to(torch.int64) + positions_draft
                assert int(slot_index_draft.max()) < ctx.pack_slots.numel(), \
                    "MTP 草稿位置超出本请求页表"
            draft_ctx = draft_context(ctx.pack_slots, positions_draft, ks_draft,
                                      ke_draft, write_rows, self.dcp is not None)
            draft_logits = self.model.mtp_forward(
                ctx.hidden.index_select(0, rows_need), next_tensor.index_select(0, need_index),
                draft_ctx, self.latent, self.index_k, self.index_scale)
            need_count = len(need_requests)
            if all(temperatures[i] == 0 for i in need_requests):
                draft_tokens = draft_logits.argmax(-1)
            else:
                temp = torch.tensor([temperatures[i] for i in need_requests],
                                    dtype=torch.float32, device=device)
                if self.rank == 0:
                    draft_tokens = sample(draft_logits, temp, torch.ones_like(temp),
                                          torch.zeros(need_count, dtype=torch.int32,
                                                      device=device))
                else:
                    draft_tokens = torch.empty(need_count, dtype=torch.int64, device=device)
            if self.world > 1:
                dist.broadcast(draft_tokens, group_src=0, group=self.group)
            self.last_draft_tokens[slot_index(need_requests), 0] = draft_tokens
            for j, request in enumerate(need_requests):
                self.last_draft_logits[slots[request]] = draft_logits[j:j + 1]

        # pinned 目标 + non_blocking：D2H 与后续事件记录重叠，不再 H2D 重建。
        ctx.cpu_sampled.copy_(sampled, non_blocking=True)
        if os.environ.get("GLM53_TRACE") and self.rank == 0:
            print(f"MTPVERIFY widths={widths} need={need_list} "
                  f"sampled={sampled.tolist()} drafts={self.last_draft_tokens[slots].tolist()}",
                  flush=True)

    @torch.inference_mode()
    def forward(self, plan):
        with torch.cuda.stream(self.stream):
            graph = self.decode_graph_for(plan)
            ctx = self.prepare_context(plan, graph)
            if graph is not None:
                ctx.logits = graph.replay()
            else:
                tokens = self.replace_tokens(ctx)
                # 层循环只在模型里保留一份，Engine 只负责缓存绑定与上下文构造。
                result = self.model.forward(tokens, ctx, self.latent, self.index_k,
                                            self.index_scale,
                                            return_hidden=self.speculative_width > 1)
                ctx.logits, ctx.hidden = result if self.speculative_width > 1 else (result, None)
        return ctx

    @torch.inference_mode()
    def forward_pp(self, plan, hidden=None, carry=(None, None, 0)):
        # PP 段只执行自己的层区间；头段返回 hidden 与 top-k carry，尾段做 LM head。
        producer = torch.cuda.current_stream()
        with torch.cuda.stream(self.stream):
            self.stream.wait_stream(producer)
            mode = "pp_head" if hidden is None else "pp_tail"
            graph = self.decode_graph_for(plan, mode)
            if graph is not None and hidden is not None:
                graph.load_boundary(hidden, carry[0], carry[1], carry[2])
            ctx = self.prepare_context(plan, graph)
            if graph is not None:
                graph.replay()
                if graph.profile.mode == "pp_head":
                    ctx.hidden, carry = graph.boundary_outputs()
                else:
                    ctx.logits = graph.logits
                    ctx.hidden = graph.hidden_out
                ctx.done.record()
                return ctx, carry
            x = (self.model.embed(self.replace_tokens(ctx)) if hidden is None else hidden)
            x, carry = self.model.forward_layers(
                x, ctx, self.latent, self.index_k, self.index_scale,
                self.start_layer, self.end_layer, carry)
            if self.speculative_width > 1:
                ctx.hidden = x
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
                if self.speculative_width > 1:
                    self._sample_spec(ctx)
                else:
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

    def commit_drafts(self, ctx, drafts):
        # 与主 token 使用同一条引擎流和 TP 收集器；漂移不要在 PP worker 的默认流里
        # 直接覆盖再等下一段 forward 继承一个不确定的 stream 状态。
        with torch.cuda.stream(self.stream):
            if self.world > 1:
                dist.broadcast(drafts, group_src=0, group=self.group)
            self.last_draft_tokens[ctx.sample_slots] = drafts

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
