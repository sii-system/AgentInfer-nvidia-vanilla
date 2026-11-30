import os

import torch

from agent_infer.kernels import glm53_paged_mqa_meta as meta

DEFAULT_ROW_BUDGET_BYTES = 2 * 1024 ** 3


def ensure_eager_index(model, index_k):
    """为 eager/MTP 前向按需分配页式 index-K 联合缓冲。

    放在 kernel 模块而不是 Glm53Model 方法里，是为了不往
    ``Glm53Model.forward`` 的静态同步契约调用图里新增同名函数；这里只做一次性
    分配，不读取 GPU 标量，也不参与图内每步执行。
    """
    if getattr(model, "index_kv", None) is not None:
        return
    if os.environ.get("GLM53_EAGER_PAGED_MQA") != "1" or not index_k:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "GLM53_EAGER_PAGED_MQA 不能在 CUDA graph 捕获时懒分配；"
            "graph 路径应在 Engine.bind_cache 预分配 index_kv")
    page = model.config.get("page_size", meta.PAGE_SIZE)
    assert page == meta.PAGE_SIZE, f"eager paged MQA 只支持 64-token 页，实际 {page}"
    dim = model.config["index_head_dim"]
    device = index_k[0].device
    model._paged_page = page
    model._paged_page_bytes = page * (dim + 4)
    model._paged_dim_arange = torch.arange(dim, device=device)
    model._paged_scale_arange = torch.arange(4, device=device)
    model._paged_num_sms = torch.cuda.get_device_properties(
        device).multi_processor_count
    buffers = []
    for view in index_k:
        assert view.shape[0] % page == 0, "index-K 槽位数必须是 page_size 的整数倍"
        buffers.append(torch.zeros(
            (view.shape[0] // page, page * (dim + 4)),
            dtype=torch.uint8, device=device))
    model.index_kv = tuple(buffers)
    if model.rank == 0:
        mib = sum(view.nbytes for view in model.index_kv) / 2 ** 20
        print(f"GLM eager paged MQA buffer pages={page} layers={len(model.index_kv)} "
              f"bytes={mib:.1f}MiB", flush=True)


def _restore_row_stride(logits):
    # 单行 DeepGEMM 结果经 DLPack 往返后可能把 stride 改写成 1；top-k v2
    # 要求行 stride 按 4 个 float 对齐。这里只改 metadata，不复制数据。
    if logits.shape[0] <= 1 and logits.stride(0) % 4 != 0:
        width = logits.shape[1]
        logits = logits.as_strided((logits.shape[0], width), ((width + 3) // 4 * 4, 1))
    return logits


def pack_page_major(index_k, index_scale, page_size=meta.PAGE_SIZE):
    """把 token-major 的 index-K/scale 复制成 DeepGEMM 的页式联合缓冲。"""
    if index_k.dim() != 2 or index_scale.dim() != 1:
        raise ValueError("index_k/index_scale 必须是二维/一维")
    rows, dim = index_k.shape
    if index_scale.shape[0] != rows:
        raise ValueError("index_k/index_scale 行数不一致")
    if rows % page_size:
        raise ValueError(f"index-K 行数 {rows} 不是 page_size {page_size} 的整数倍")
    pages = rows // page_size
    page_bytes = page_size * (dim + 4)
    kv = torch.zeros((pages, page_bytes), dtype=torch.uint8, device=index_k.device)
    flat = kv.view(-1)
    page_base = (torch.arange(pages, device=index_k.device, dtype=torch.int64)
                 .view(-1, 1, 1) * page_bytes)
    slot_off = (torch.arange(page_size, device=index_k.device, dtype=torch.int64)
                .view(1, -1, 1))
    dim_off = torch.arange(dim, device=index_k.device, dtype=torch.int64).view(1, 1, -1)
    k_bytes = index_k.contiguous().view(torch.uint8).view(pages, page_size, dim)
    flat[(page_base + slot_off * dim + dim_off).reshape(-1)] = k_bytes.reshape(-1)
    scale_off = torch.arange(4, device=index_k.device, dtype=torch.int64).view(1, 1, -1)
    scale_bytes = index_scale.contiguous().view(torch.uint8).view(pages, page_size, 4)
    flat[(page_base + page_size * dim + slot_off * 4 + scale_off).reshape(-1)] = (
        scale_bytes.reshape(-1))
    return kv


def build_block_table(ks, ke, pack_slots, page_size=meta.PAGE_SIZE):
    """按每行 ks/ke 从 packed 物理槽位构造页表，返回页表/长度/最大页数。"""
    if ks.numel() != ke.numel():
        raise ValueError("ks/ke 行数不一致")
    rows = ks.numel()
    if rows and pack_slots.numel() == 0:
        raise ValueError("非空可见窗口没有 pack_slots")
    lengths = (ke.to(torch.int64) - ks.to(torch.int64)).to(torch.int32)
    if rows == 0:
        return (torch.zeros((0, 0), dtype=torch.int32, device=ks.device), lengths, 0)
    max_length = int(lengths.max().item())
    if max_length < 0:
        raise ValueError("可见窗口出现负长度")
    max_pages = (max_length + page_size - 1) // page_size
    if max_pages == 0:
        return (torch.zeros((rows, 0), dtype=torch.int32, device=ks.device), lengths, 0)
    offsets = (torch.arange(max_pages, device=ks.device, dtype=torch.int64) * page_size)
    gather_index = ks.to(torch.int64).unsqueeze(1) + offsets.unsqueeze(0)
    valid = offsets.unsqueeze(0) < lengths.unsqueeze(1)
    if os.environ.get("GLM53_TRACE"):
        assert int(gather_index[valid].min()) >= 0, "页表索引出现负值"
        assert int(gather_index[valid].max()) < pack_slots.numel(), "页表索引越界"
        page_starts = pack_slots[gather_index[valid]]
        assert bool((page_starts % page_size == 0).all()), "物理页首槽位未对齐"
    clamped = gather_index.clamp(0, max(pack_slots.numel() - 1, 0))
    page_ids = (pack_slots[clamped].to(torch.int64) // page_size).to(torch.int32)
    block_table = torch.where(valid, page_ids, torch.zeros_like(page_ids)).contiguous()
    return block_table, lengths, max_pages


def build_plan(ks, ke, pack_slots, page_size, num_sms,
               row_budget_bytes=DEFAULT_ROW_BUDGET_BYTES):
    """一次性构造 eager 前向要复用的分块页表与 schedule metadata。"""
    lengths = (ke.to(torch.int64) - ks.to(torch.int64)).to(torch.int32)
    rows = lengths.numel()
    if rows == 0:
        return []
    max_length = int(lengths.max().item())
    if max_length < 0:
        raise ValueError("可见窗口出现负长度")
    max_pages = (max_length + page_size - 1) // page_size
    if max_pages == 0:
        return [(0, rows, torch.zeros((rows, 0), dtype=torch.int32, device=ks.device),
                 torch.zeros((rows, 1), dtype=torch.int32, device=ks.device),
                 lengths, None, 0)]
    width = max_pages * page_size
    row_bytes = -(-width // 256) * 256 * 4
    max_rows = max(1, row_budget_bytes // max(row_bytes, 1))
    from agent_infer.kernels.fp8_blockwise import _deep_gemm

    deep_gemm, _ = _deep_gemm()
    chunks = []
    for begin in range(0, rows, max_rows):
        end = min(begin + max_rows, rows)
        block_table, chunk_lengths, chunk_pages = build_block_table(
            ks[begin:end], ke[begin:end], pack_slots, page_size)
        if chunk_pages == 0:
            context_lens = torch.zeros((end - begin, 1), dtype=torch.int32,
                                       device=ks.device)
            schedule, max_seq_len = None, 0
        else:
            context_lens = chunk_lengths.view(-1, 1).contiguous()
            schedule = deep_gemm.get_paged_mqa_logits_metadata(
                context_lens, page_size, num_sms)
            max_seq_len = chunk_pages * page_size
        chunks.append((begin, end, block_table, context_lens, chunk_lengths,
                       schedule, max_seq_len))
    return chunks


def paged_mqa_logits(q_fp8, weights, index_kv, block_table, context_lens, schedule,
                     max_seq_len, page_size):
    from agent_infer.kernels.fp8_blockwise import _deep_gemm

    dim = q_fp8.shape[-1]
    if index_kv.shape[1] != page_size * (dim + 4):
        raise ValueError(
            f"页式 index-K 行宽 {index_kv.shape[1]} 与 page_size/head_dim 不符")
    kv = index_kv.view(index_kv.shape[0], page_size, 1, dim + 4)
    deep_gemm, _ = _deep_gemm()
    logits = deep_gemm.fp8_paged_mqa_logits(
        q_fp8.unsqueeze(1), kv, weights, context_lens, block_table, schedule,
        max_seq_len, clean_logits=False)
    return _restore_row_stride(logits)


def topk_paged_slots(logits, lengths, block_table, page_size, k):
    rows = logits.shape[0]
    lengths = lengths.to(torch.int32).contiguous()
    if block_table.shape[1] == 0 or logits.shape[1] == 0:
        return (torch.full((rows, k), -1, dtype=torch.int32, device=logits.device),
                lengths.clamp(max=k))
    if k == 2048:
        import sgl_kernel

        raw = sgl_kernel.fast_topk_v2(
            logits, lengths, k,
            row_starts=torch.zeros_like(lengths))
    else:
        import flashinfer

        take = logits.shape[1]
        positions = torch.arange(take, device=logits.device).unsqueeze(0)
        invalid = positions >= lengths.unsqueeze(1)
        masked = logits.clone().masked_fill_(invalid, float("-inf"))
        raw = torch.full((rows, k), -1, dtype=torch.int32, device=logits.device)
        width = min(k, take)
        if width:
            _, picked = flashinfer.top_k(masked.contiguous(), width, sorted=True)
            picked = picked.to(torch.int32).masked_fill(picked >= lengths.unsqueeze(1), -1)
            raw[:, :width] = picked
    page_index = raw.clamp(min=0) // page_size
    offset = raw.clamp(min=0) % page_size
    page_index = page_index.clamp(max=block_table.shape[1] - 1)
    page_ids = block_table.gather(1, page_index.long()).to(torch.int64)
    slots = (page_ids * page_size + offset).to(torch.int32)
    slots = torch.where(raw >= 0, slots, torch.full_like(slots, -1))
    return slots, lengths.clamp(max=k)


def index_topk_paged(plan, q_fp8, weights, index_kv, page_size, k):
    rows = q_fp8.shape[0]
    if rows and not plan:
        raise ValueError("非空 query 没有 paged indexer plan")
    slots = torch.full((rows, k), -1, dtype=torch.int32, device=q_fp8.device)
    lens = torch.empty(rows, dtype=torch.int32, device=q_fp8.device)
    covered = 0
    for begin, end, block_table, context_lens, lengths, schedule, max_seq_len in plan:
        if begin != covered:
            raise ValueError(f"paged indexer plan 行区间不连续: {begin} != {covered}")
        covered = end
        if max_seq_len == 0:
            slots[begin:end].fill_(-1)
            lens[begin:end] = lengths.clamp(max=k)
            continue
        logits = paged_mqa_logits(
            q_fp8[begin:end], weights[begin:end], index_kv, block_table,
            context_lens, schedule, max_seq_len, page_size)
        chunk_slots, chunk_lens = topk_paged_slots(
            logits, lengths, block_table, page_size, k)
        slots[begin:end] = chunk_slots
        lens[begin:end] = chunk_lens
    if covered != rows:
        raise ValueError(f"paged indexer plan 未覆盖全部 {rows} 行，实际 {covered}")
    return slots, lens
