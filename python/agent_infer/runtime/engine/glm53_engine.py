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
        # 第一版服务闭环只接 SGLang 的 single-step MTP/top-k=1：
        # 每轮 target verify 最多接受一个草稿 token、再产出一个 target token。
        self.speculative_width = config.get("speculative_width", 1)
        assert self.speculative_width in (1, 2), "当前只支持 speculative_width=1 或 MTP top-k=1 的 2"
        if self.speculative_width == 2:
            assert config["model_config"].get("mtp_layers", 0) > 0, \
                "speculative_width=2 要求 checkpoint 提供 MTP 层"
            assert not config.get("decode_cuda_graph", False), \
                "单步 MTP 首版只支持 eager target_verify，不能与当前 decode graph 同时开启"
            assert os.environ.get("GLM53_FLASHMLA", "0") == "0", (
                "PP2+TP4+DCP4+MTP 必须显式设置 GLM53_FLASHMLA=0："
                "FlashMLA verify 当前未达到同拓扑 greedy 对照")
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
        if self.speculative_width <= 1:
            return tokens
        offset = 0
        for slot, width in zip(ctx.plan.sample_slots, ctx.speculative_widths):
            rows = ctx.sample_rows[offset + 1:offset + width]
            if rows.numel():
                tokens[rows] = self.last_draft_tokens[slot, :rows.numel()]
            offset += width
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
        # MTP 是一行 draft，但可见窗口仍是请求的全历史。plan 中其它请求的
        # 元数据原样复用，只有当前行的位置/写地址变为局部局部 row。
        values = dict(vars(ctx))
        # 与 SGLang/独立 MTP 检查一致：主模型最后一行 hidden 属于 p，
        # 当前新采样的输入 token 属于 p+1。MTP 的 RoPE、latent 与 index 写在
        # p+1；调度器只为下一次验证保留该 slack 页，不会把它当已接受 token。
        new_position = ctx.positions[row] + 1
        # p+1 未必与 p 物理相邻：页边界、空闲页复用或非零前缀命中时，
        # 都要用公开页表再映回物理槽位，而不是把 write_rows 简单加一。
        slot_index = ctx.ks[row] + new_position
        if not 0 <= int(slot_index) < ctx.pack_slots.numel():
            raise IndexError(f"MTP 草稿位置超出本请求页表: packed={int(slot_index)}")
        write_row = ctx.pack_slots[slot_index].to(torch.int64)
        values.update(
            positions=new_position.view(1),
            write_rows=write_row.view(1),
            ks=ctx.ks[row:row + 1],
            ke=(ctx.ks[row] + new_position + 1).to(torch.int32).view(1),
            sample_rows=torch.tensor([0], dtype=torch.int64, device=ctx.positions.device),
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
        from agent_infer.kernels.speculative_sampling import rejection_sample

        assert self.model.mtp_layer is not None, "MTP 尾段没有加载草稿层"
        if len(ctx.speculative_widths) != len(ctx.plan.sample_slots):
            raise ValueError("MTP 计划缺少逐请求验证宽度，不能静默退化为 token 退休")
        sampled, next_tokens, accepted_rows, temperatures, lengths = [], [], [], [], []
        if os.environ.get("GLM53_TRACE") and self.rank == 0:
            print(f"MTPVERIFY widths={ctx.speculative_widths} "
                  f"sample_rows={ctx.plan.sample_rows} "
                  f"engine_width={self.speculative_width} "
                  f"candidates={self.last_draft_tokens[ctx.plan.sample_slots].tolist()}", flush=True)
        offset = 0
        for index, (slot, width) in enumerate(zip(ctx.plan.sample_slots,
                                                 ctx.speculative_widths)):
            rows = ctx.sample_rows[offset:offset + width]
            logits = ctx.logits[offset:offset + width]
            if os.environ.get("GLM53_TRACE") and self.rank == 0 and width > 1:
                print(f"MTPVERIFY slot={slot} rows={rows.tolist()} "
                      f"logits={tuple(logits.shape)} draft={self.last_draft_logits[slot] is not None}",
                      flush=True)
            temperature = ctx.plan.temperature[index]
            top_p, top_k = ctx.plan.top_p[index], ctx.plan.top_k[index]
            temperatures.append(temperature)
            if temperature == 0:
                # 逐位标量比较只决定接受数，草稿仍来自上一轮保存的 MTP 结果。
                target = logits.argmax(-1)
                accepted = 1
                for i in range(width - 1):
                    if int(target[i]) != int(self.last_draft_tokens[slot, i]):
                        break
                    accepted += 1
                tokens = []
                for i in range(accepted):
                    tokens.append(int(self.last_draft_tokens[slot, i])
                                  if i < accepted - 1 and i < width - 1 else int(target[i]))
                tokens += [-1] * (width - len(tokens))
                sampled.extend(tokens)
                next_tokens.append(tokens[accepted - 1])
                length = accepted
            elif width == 1:
                if self.rank == 0:
                    params = [torch.tensor([value], dtype=dtype, device="cuda")
                              for value, dtype in ((temperature, torch.float32),
                                                   (top_p, torch.float32), (top_k, torch.int32))]
                    next_token = sample(logits, *params)
                    sampled_token = int(next_token[0])
                else:
                    next_token = torch.zeros(1, device="cuda", dtype=torch.int64)
                    sampled_token = 0
                sampled.append(sampled_token)
                next_tokens.append(sampled_token)
                length = 1
            else:
                # SGLang chain_speculative_sampling 语义：草稿分布先接受/拒绝，
                # 第一个拒绝位置由 target residual 分布采样，不能拿独立 sample 比较。
                assert top_k in (0, logits.shape[-1]) and top_p >= 1.0, (
                    "MTP rejection sampling 当前要求 top_k=0、top_p=1，不能静默改变目标分布")
                assert self.last_draft_logits[slot] is not None, (
                    "首次 MTP verify 之前必须先从 prompt 最后一个 hidden 生成草稿")
                draft_logits = self.last_draft_logits[slot][:width - 1]
                target_probs = torch.softmax(logits / max(temperature, 1e-5), -1).unsqueeze(0)
                draft_probs = torch.softmax(draft_logits / max(temperature, 1e-5), -1).unsqueeze(0)
                draft_ids = self.last_draft_tokens[slot, :width - 1].unsqueeze(0)
                if self.rank == 0:
                    result = rejection_sample(draft_ids, target_probs, draft_probs)
                    # FlashInfer 的 chain API 返回 int32；必须在广播前统一成
                    # 其它 rank 的 int64 接收布局，不能在汇合之后才改 dtype。
                    tokens, accepted_lengths = result.tokens.to(torch.int64), result.lengths
                else:
                    tokens = torch.zeros((1, width), device="cuda", dtype=torch.int64)
                    accepted_lengths = torch.zeros(1, device="cuda", dtype=torch.int32)
                if self.world > 1:
                    dist.broadcast(tokens, group_src=0, group=self.group)
                    dist.broadcast(accepted_lengths, group_src=0, group=self.group)
                tokens = tokens[0].to(torch.int64)
                length = int(accepted_lengths[0])
                sampled.extend(tokens.tolist() + [-1] * (width - len(tokens)))
                next_tokens.append(int(tokens[length - 1]))
            accepted_rows.append(int(rows[length - 1]))
            lengths.append(length)
            offset += width
        ctx.pending_sampled = sampled
        next_tensor = torch.tensor(next_tokens, dtype=torch.int64, device="cuda")
        self.commit_sampled(ctx, next_tensor)
        eos = set(self.config["model_config"]["eos_token_id"])
        limits = getattr(ctx.plan, "sample_max_reached", [False] * len(accepted_rows))
        for index, (slot, row) in enumerate(zip(ctx.plan.sample_slots, accepted_rows)):
            # commit_sampled 会把 GPU next_tensor 广播给其它 rank；这里的
            # Python next_tokens 在 width=1 时仍是占位值，不能用来决定 EOS。
            if (int(next_tensor[index]) in eos or
                    (limits[index] and lengths[index] >= ctx.speculative_widths[index])):
                # 不会再有下一轮的请求不写 p+1；拒绝或仍有剩余额度时才需要草稿。
                continue
            self._prime_mtp(ctx, row)
            next_id = next_tensor[index:index + 1]
            draft_ctx = self._draft_context(ctx, row)
            draft = self.model.mtp_forward(
                ctx.hidden[row:row + 1], next_id, draft_ctx, self.latent,
                self.index_k, self.index_scale)
            self.last_draft_logits[slot] = draft
            if self.rank == 0:
                if temperatures[index] == 0:
                    draft_token = draft.argmax(-1)
                else:
                    params = [torch.tensor([value], dtype=dtype, device="cuda")
                              for value, dtype in ((temperatures[index], torch.float32),
                                                   (1.0, torch.float32), (0, torch.int32))]
                    draft_token = sample(draft, *params)
            else:
                draft_token = torch.empty(1, device="cuda", dtype=torch.int64)
            if self.world > 1:
                dist.broadcast(draft_token, group_src=0, group=self.group)
            self.last_draft_tokens[slot, 0] = draft_token[0]
        ctx.cpu_sampled.copy_(torch.tensor(sampled, dtype=torch.int64))
        if os.environ.get("GLM53_TRACE") and self.rank == 0:
            print(f"MTPVERIFY sampled={sampled}", flush=True)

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
            graph = self.decode_graph_for(plan) if hidden is None else None
            ctx = self.prepare_context(plan, graph)
            if graph is not None:
                ctx.logits = graph.replay()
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
