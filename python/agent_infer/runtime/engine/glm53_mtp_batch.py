"""单步 MTP 的批量化编排。

这里只做多请求 verify 行到草稿行的张量/主机列表编排，不调用 flashinfer/triton，
因此可以在 CPU 上用 mock 采样器验证「批量化路径」与「逐请求路径」语义等价。
真正的采样 kernel 仍由 ``Glm53Engine`` 调用。

语义不变量（与逐请求实现一致）：

- packed verify 行按请求顺序拼接，每请求宽度为 1（无草稿）或 2（top-k=1 单步）。
- 接受 token 的行号 = ``sample_rows[offset_i + length_i - 1]``，全程设备端计算，
  不做 GPU→CPU 同步。
- 草稿写在接受 token 的下一逻辑位置 ``p+1``；物理槽位必须经页表 ``pack_slots``
  回映，不能假设 ``write_rows+1`` 连续。
- 只有既非 EOS、也未用尽输出额度的请求才构造下一轮草稿。
"""

from types import SimpleNamespace

import torch


def row_offsets(widths):
    """每个请求在 packed verify 行里的起点，长度 ``len(widths)+1``。"""
    offsets = [0]
    for width in widths:
        width = int(width)
        if width <= 0:
            raise ValueError(f"投机宽度必须为正: {width}")
        offsets.append(offsets[-1] + width)
    return offsets


def accepted_rows(offsets, lengths, sample_rows):
    """每请求接受 token 在真实 batch 里的行号（设备端，无同步）。

    ``lengths`` 是 (n,) 接受数（含 target bonus），``offsets`` 是主机起点列表，
    ``sample_rows`` 是 packed 行 → 真实行号的映射。
    """
    device = lengths.device
    starts = torch.tensor(offsets[:-1], dtype=torch.int64, device=device)
    packed = starts + lengths.to(torch.int64) - 1
    return sample_rows.index_select(0, packed)


def draft_metadata(positions, ks, pack_slots, rows):
    """由接受行构造 MTP 草稿行的位置/写地址/可见窗口。

    返回 ``(positions_draft, ks_draft, ke_draft, write_rows)``，全部与 ``rows``
    同长度、同设备。``ke = ks + (p+1) + 1``，即草稿位置对请求历史的可见上界。
    """
    # 真实引擎里这些张量都在同一设备；CPU 单测会直接传入 CPU positions，
    # 这里统一到 rows 所在设备，避免索引设备不一致（正常路径不会产生搬运）。
    device = rows.device
    if positions.device != device:
        positions = positions.to(device)
    if ks.device != device:
        ks = ks.to(device)
    if pack_slots.device != device:
        pack_slots = pack_slots.to(device)
    positions_draft = positions.index_select(0, rows) + 1
    ks_draft = ks.index_select(0, rows)
    slot_index = ks_draft.to(torch.int64) + positions_draft
    write_rows = pack_slots.index_select(0, slot_index).to(torch.int64)
    ke_draft = (slot_index + 1).to(torch.int32)
    return positions_draft, ks_draft, ke_draft, write_rows


def needs_draft_mask(next_tokens, lengths, widths, sample_max_reached, eos_ids):
    """哪些请求还需要下一轮草稿；EOS 或额度用尽后不再写 p+1。"""
    device = next_tokens.device
    eos = torch.tensor(sorted({int(t) for t in eos_ids}), dtype=torch.int64, device=device)
    if eos.numel():
        is_eos = (next_tokens.unsqueeze(1) == eos.unsqueeze(0)).any(dim=1)
    else:
        is_eos = torch.zeros(next_tokens.shape, dtype=torch.bool, device=device)
    limits = torch.tensor([bool(x) for x in sample_max_reached],
                          dtype=torch.bool, device=device)
    width_t = torch.tensor([int(w) for w in widths], dtype=torch.int64, device=device)
    limit_hit = limits & (lengths.to(torch.int64) >= width_t)
    return ~(is_eos | limit_hit)


def draft_context(pack_slots, positions_draft, ks_draft, ke_draft, write_rows,
                  dcp_decode):
    """多请求草稿行的模型上下文：共享同一张 packed 页表，逐行走自己的可见窗口。"""
    count = positions_draft.shape[0]
    return SimpleNamespace(
        positions=positions_draft,
        write_rows=write_rows,
        ks=ks_draft,
        ke=ke_draft,
        pack_slots=pack_slots,
        sample_rows=torch.arange(count, dtype=torch.int64, device=positions_draft.device),
        # is_target_verify=True 让 indexer 走覆盖整张 packed 页表的单次 top-k，
        # 每行用各自 ks/ke 截断；不按请求切列，避免把草稿误判成 prompt extend。
        is_target_verify=True,
        request_indptr=(0, count),
        pack_starts=(0, pack_slots.shape[0]),
        dcp_decode=dcp_decode,
        plan=SimpleNamespace(sample_rows=list(range(count))),
    )
