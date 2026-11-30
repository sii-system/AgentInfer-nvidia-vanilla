from types import SimpleNamespace

import torch

from agent_infer.kernels import glm53_paged_mqa
from agent_infer.models.glm53_model import Glm53Model


PAGE = 64
HEAD_DIM = 128
HEADS = 32
TOPK = 2048


def expand_pages(page_ids):
    return [page * PAGE + offset for page in page_ids for offset in range(PAGE)]


def build_inputs():
    torch.manual_seed(20261130)
    device = "cuda"
    total_pages = 12
    index_k = (torch.randn(total_pages * PAGE, HEAD_DIM, device=device,
                           dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn)
    index_scale = torch.rand(total_pages * PAGE, device=device,
                             dtype=torch.float32) * 0.01 + 1e-4
    request_pages = [[5, 2, 9], [1, 7], [3]]
    pack_slots = []
    for pages in request_pages:
        pack_slots.extend(expand_pages(pages))
    pack_slots = torch.tensor(pack_slots, device=device, dtype=torch.int32)
    # 请求 0 是 prefill 多行，请求 1 是 target-verify 两行，请求 2 是单行 decode。
    positions = [0, 1, 63, 64, 149, 98, 99, 0]
    request_indptr = [0, 5, 7, 8]
    pack_starts = [0, 192, 320, 384]
    ks = [0, 0, 0, 0, 0, 192, 192, 320]
    ks = torch.tensor(ks, device=device, dtype=torch.int32)
    positions = torch.tensor(positions, device=device, dtype=torch.int32)
    ke = (ks + positions + 1).to(torch.int32)
    q_fp8 = (torch.randn(len(positions), HEADS, HEAD_DIM, device=device,
                         dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn)
    weights = torch.rand(len(positions), HEADS, device=device,
                         dtype=torch.float32) * 0.1
    return (index_k, index_scale, pack_slots, ks, ke, positions, request_indptr,
            pack_starts, q_fp8, weights)


def dense_reference(model, index_k, index_scale, pack_slots, ks, ke, q_fp8, weights):
    packed_k = index_k[pack_slots]
    packed_scale = index_scale[pack_slots]
    from agent_infer.kernels.fp8_blockwise import _deep_gemm

    deep_gemm, _ = _deep_gemm()
    logits = deep_gemm.fp8_mqa_logits(
        q_fp8, (packed_k, packed_scale), weights, ks, ke, clean_logits=False)
    slots, lens = model._slots_from_logits(logits, (ks, ke), pack_slots, TOPK)
    return logits, slots, lens


def compare_topk(got, expected, rows):
    assert got.shape == expected.shape
    assert got.shape[0] == rows
    for row in range(rows):
        got_valid = got[row][got[row] >= 0].sort().values
        expected_valid = expected[row][expected[row] >= 0].sort().values
        assert torch.equal(got_valid, expected_valid), (
            f"行 {row} 的 top-k 物理槽位不一致: {got_valid.tolist()} != "
            f"{expected_valid.tolist()}")


def torch_topk_paged_slots(logits, lengths, block_table, page_size, k):
    rows = logits.shape[0]
    slots = torch.full((rows, k), -1, dtype=torch.int32, device=logits.device)
    for row in range(rows):
        length = int(lengths[row])
        take = min(k, length)
        if not take:
            continue
        indices = torch.topk(logits[row, :length], take, sorted=False).indices
        page_index = indices // page_size
        offset = indices % page_size
        slots[row, :take] = block_table[row, page_index] * page_size + offset
    return slots


def torch_topk_dense_slots(logits, lengths, ks, pack_slots, k):
    rows = logits.shape[0]
    slots = torch.full((rows, k), -1, dtype=torch.int32, device=logits.device)
    for row in range(rows):
        length = int(lengths[row])
        take = min(k, length)
        if not take:
            continue
        start = int(ks[row])
        indices = torch.topk(logits[row, start:start + length], take, sorted=False).indices
        slots[row, :take] = pack_slots[start + indices]
    return slots


def main():
    assert torch.cuda.is_available(), "本测试需要单卡 CUDA"
    device = torch.device("cuda")
    (index_k, index_scale, pack_slots, ks, ke, positions, request_indptr,
     pack_starts, q_fp8, weights) = build_inputs()
    rows = q_fp8.shape[0]
    index_kv = glm53_paged_mqa.pack_page_major(index_k, index_scale, PAGE)
    model = Glm53Model.__new__(Glm53Model)
    model.config = {"index_topk": TOPK, "page_size": PAGE, "index_head_dim": HEAD_DIM}
    model._paged_page = PAGE
    model._paged_num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    model.index_kv = (index_kv,)

    dense_logits, dense_slots, dense_lens = dense_reference(
        model, index_k, index_scale, pack_slots, ks, ke, q_fp8, weights)
    assert dense_slots.shape == (rows, TOPK)
    ctx = SimpleNamespace(ks=ks, ke=ke, pack_slots=pack_slots, paged_quota=None,
                          request_indptr=request_indptr, pack_starts=pack_starts,
                          positions=positions)
    paged = model._paged_index_meta(ctx, rows)
    assert paged[0] == "eager" and len(paged[1]) == 1, "eager 页表规划未走单块"
    begin, end, block_table, context_lens, lengths, schedule, max_seq_len = paged[1][0]
    assert (begin, end) == (0, rows)
    assert block_table.tolist() == [
        [5, 0, 0],
        [5, 0, 0],
        [5, 0, 0],
        [5, 2, 0],
        [5, 2, 9],
        [1, 7, 0],
        [1, 7, 0],
        [3, 0, 0],
    ]
    assert lengths.tolist() == [1, 2, 64, 65, 150, 99, 100, 1]
    assert max_seq_len == 3 * PAGE
    logits = glm53_paged_mqa.paged_mqa_logits(
        q_fp8, weights, index_kv, block_table, context_lens, schedule,
        max_seq_len, PAGE)
    assert logits.shape == (rows, max_seq_len)
    for row in range(rows):
        length = int(lengths[row])
        start = int(ks[row])
        assert torch.equal(logits[row, :length], dense_logits[row, start:start + length]), (
            f"行 {row} 的 paged/dense logits 不一致")
    # 先用 torch.topk 对同一份 logits 做确定性参考，验证页表映射本身。
    dense_ref = torch_topk_dense_slots(dense_logits, lengths, ks, pack_slots, 8)
    paged_ref = torch_topk_paged_slots(logits, lengths, block_table, PAGE, 8)
    compare_topk(paged_ref, dense_ref, rows)
    slots8, lens8 = glm53_paged_mqa.index_topk_paged(
        paged[1], q_fp8, weights, index_kv, PAGE, 8)
    assert slots8.dtype == torch.int32 and lens8.dtype == torch.int32
    assert torch.equal(lens8, lengths.clamp(max=8)), "top-k 有效长度不一致"
    compare_topk(slots8, paged_ref, rows)
    assert set((slots8[4][slots8[4] >= 0] // PAGE).tolist()) <= {5, 2, 9}
    assert set((slots8[5][slots8[5] >= 0] // PAGE).tolist()) <= {1, 7}

    # 生产 top-k=2048 走 fast_topk_v2；这里校验契约、有效长度和物理槽位范围。
    slots, lens = glm53_paged_mqa.index_topk_paged(
        paged[1], q_fp8, weights, index_kv, PAGE, TOPK)
    assert slots.shape == (rows, TOPK) and lens.shape == (rows,)
    assert torch.equal(lens, dense_lens), "top-k 有效长度不一致"
    valid_slots = slots[slots >= 0]
    assert valid_slots.numel() > 0
    assert int(valid_slots.max()) < index_k.shape[0], "top-k 返回了越界物理槽位"

    # 强制每行一个 chunk，验证分块 schedule 与行拼接不改变物理页映射。
    chunked_plan = glm53_paged_mqa.build_plan(
        ks, ke, pack_slots, PAGE, model._paged_num_sms, row_budget_bytes=1024)
    assert len(chunked_plan) == rows
    chunked_slots, chunked_lens = glm53_paged_mqa.index_topk_paged(
        chunked_plan, q_fp8, weights, index_kv, PAGE, 8)
    assert torch.equal(chunked_lens, lens8), "row chunk 改变了有效长度"
    compare_topk(chunked_slots, slots8, rows)

    # MTP draft 的 ks 落在请求 1 的页表中间；页首必须从 ks 取，不能从 0 取。
    draft_ks = torch.tensor([192], device=device, dtype=torch.int32)
    draft_ke = torch.tensor([293], device=device, dtype=torch.int32)
    draft_plan = glm53_paged_mqa.build_plan(
        draft_ks, draft_ke, pack_slots, PAGE, model._paged_num_sms)
    draft_block = draft_plan[0][2]
    assert draft_block.tolist() == [[1, 7]], "MTP draft 页表没有使用 ks 偏移"
    draft_slots, draft_lens = glm53_paged_mqa.index_topk_paged(
        draft_plan, q_fp8[5:6], weights[5:6], index_kv, PAGE, 8)
    assert draft_lens.tolist() == [8], "top-k=8 的有效长度应为 8，而不是完整窗口 101"
    draft_logits = glm53_paged_mqa.paged_mqa_logits(
        q_fp8[5:6], weights[5:6], index_kv, draft_block, draft_plan[0][3],
        draft_plan[0][5], draft_plan[0][6], PAGE)
    draft_context_lens = draft_ke - draft_ks
    draft_ref = torch_topk_paged_slots(
        draft_logits, draft_context_lens, draft_block, PAGE, 8)
    compare_topk(draft_slots, draft_ref, 1)
    print("paged MQA：非连续页、多请求、prefill/decode、row chunk、MTP ks 偏移")
    print("logits 逐位一致；top-k 物理槽位集合与有效长度一致；输出 shape OK")


if __name__ == "__main__":
    main()
