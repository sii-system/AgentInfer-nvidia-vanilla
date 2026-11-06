from types import SimpleNamespace

import flashinfer
import torch


class DecodeGraph:
    # 每个实际 decode batch size 使用独立固定输入和页表，逐轮只更新内容。
    def __init__(self, size, engine):
        self.size, self.engine = size, engine
        self.sources = torch.arange(size, device="cuda", dtype=torch.int64)
        self.positions = torch.zeros(size, device="cuda", dtype=torch.int32)
        self.sample_rows = torch.arange(size, device="cuda", dtype=torch.int64)
        self.plan = SimpleNamespace(sample_rows=list(range(size)))
        self.qo_indptr = torch.arange(size + 1, device="cuda", dtype=torch.int32)
        self.cache_groups, self.planning_done = [], []
        shared = engine.cache_pool.shared
        for i, spec in enumerate(engine.cache_groups):
            assert spec.policy == "full", "默认 decode graph 使用 Full 缓存组"
            capacity = engine.cache_pool.capacities[0 if shared else i]
            first = i * size if shared else 0
            assert size <= engine.config["max_requests"] and first + size <= capacity
            indptr = torch.arange(size + 1, device="cuda", dtype=torch.int32)
            indices = torch.zeros(size * capacity, device="cuda", dtype=torch.int32)
            last = torch.ones(size, device="cuda", dtype=torch.int32)
            attention = flashinfer.BatchPrefillWithPagedKVCacheWrapper(engine.workspace, "NHD",
                use_cuda_graph=True, backend="fa2", qo_indptr_buf=self.qo_indptr,
                paged_kv_indptr_buf=indptr, paged_kv_indices_buf=indices, paged_kv_last_page_len_buf=last)
            self.cache_groups.append(SimpleNamespace(attention=attention,
                writes=torch.arange(first, first + size, device="cuda", dtype=torch.int64) * spec.block_tokens,
                capacity=size * capacity, initial_indices=list(range(first, first + size))))
            self.planning_done.append(torch.cuda.Event())
        self.graph, self.replays = torch.cuda.CUDAGraph(), 0

    def plan_attention(self, index, indptr, indices, last, host):
        engine = self.engine
        spec, group = engine.cache_groups[index], self.cache_groups[index]
        assert len(indices) <= group.capacity
        group.attention.plan(host(list(range(self.size + 1)), torch.int32), host(indptr, torch.int32),
            host(indices, torch.int32), host(last, torch.int32), engine.model.q_heads,
            engine.model.kv_heads, engine.config["model_config"]["head_dim"], spec.block_tokens,
            causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
            non_blocking=True, disable_split_kv=True)
        self.planning_done[index].record()

    @torch.inference_mode()
    def capture(self):
        pinned = []

        def host(values, dtype):
            tensor = torch.tensor(values, dtype=dtype, pin_memory=True)
            pinned.append(tensor)
            return tensor

        for i, group in enumerate(self.cache_groups):
            self.plan_attention(i, list(range(self.size + 1)), group.initial_indices, [1] * self.size, host)
        engine = self.engine

        def forward():
            tokens = engine.last_sampled_tokens[self.sources]
            return engine.model.forward(tokens, self, engine.key_cache, engine.value_cache)

        for _ in range(3):
            forward()
        engine.stream.synchronize()
        with torch.cuda.graph(self.graph, stream=engine.stream):
            self.logits = forward()
        engine.stream.synchronize()

    def prepare(self, plan, host):
        assert plan.qo_indptr == list(range(self.size + 1))
        assert plan.sample_rows == list(range(self.size)) and len(plan.sample_slots) == self.size
        self.sources.copy_(host(plan.sources, torch.int64), non_blocking=True)
        self.positions.copy_(host(plan.positions, torch.int32), non_blocking=True)
        for i, (group, data) in enumerate(zip(self.cache_groups, plan.cache_groups, strict=True)):
            # 保护 wrapper 内部复用的 pinned staging；不等待上一轮模型执行结束。
            self.planning_done[i].synchronize()
            group.writes.copy_(host(data.writes, torch.int64), non_blocking=True)
            self.plan_attention(i, data.indptr, data.indices, data.last_page_len, host)

    def replay(self):
        self.graph.replay()
        self.replays += 1
        return self.logits
