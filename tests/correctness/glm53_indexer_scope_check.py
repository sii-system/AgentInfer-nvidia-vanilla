from types import SimpleNamespace

import torch

from agent_infer.models.glm53_model import Glm53Model
from glm53_check import build_indexer_layer, reduced_full_config


def main():
    torch.manual_seed(73)
    cfg = reduced_full_config()
    model = Glm53Model.__new__(Glm53Model)
    model.config, model.world, model.rank, model.group = cfg, 1, 0, None
    layer = build_indexer_layer(cfg)
    history, req0_rows = 96, 4
    rows = req0_rows + 1
    x_norm = torch.randn(rows, cfg["hidden_size"], device="cuda", dtype=torch.bfloat16) * 0.1
    q_lora = torch.randn(rows, cfg["q_lora_rank"], device="cuda", dtype=torch.bfloat16) * 0.1
    positions = torch.cat((torch.arange(history - req0_rows, history, device="cuda"),
                           torch.tensor([history - 1], device="cuda"))).to(torch.int32)
    ks = torch.cat((torch.zeros(req0_rows, device="cuda", dtype=torch.int32),
                    torch.tensor([history], device="cuda", dtype=torch.int32)))
    ke = torch.cat((positions[:req0_rows].to(torch.int32) + 1,
                    torch.tensor([2 * history], device="cuda", dtype=torch.int32)))
    # 两个 request 的页表连续拼接，但物理槽位可完全不同。
    pack_slots = torch.cat((torch.arange(history, device="cuda", dtype=torch.int32),
                            history + 32 + torch.arange(history, device="cuda",
                                                        dtype=torch.int32)))
    arena_rows = 2 * history + 32
    index_k = (torch.randn(arena_rows, cfg["index_head_dim"], device="cuda",
                           dtype=torch.bfloat16) * 0.1).to(torch.float8_e4m3fn)
    index_scale = torch.rand(arena_rows, device="cuda", dtype=torch.float32) * 0.01 + 1e-4
    packed_k, packed_scale = index_k[pack_slots], index_scale[pack_slots]
    ctx = SimpleNamespace(
        ks=ks, ke=ke, pack_slots=pack_slots,
        request_indptr=[0, req0_rows, rows], pack_starts=[0, history, 2 * history])

    expected = model.index_topk(layer, x_norm, q_lora, positions, packed_k, packed_scale,
                                (ks, ke), pack_slots)
    got = model.index_topk_for_context(layer, x_norm, q_lora, positions, packed_k,
                                       packed_scale, (ks, ke), ctx)
    assert torch.equal(got[0], expected[0]), "按 request 切列改变了 top-k 物理槽位"
    assert torch.equal(got[1], expected[1]), "按 request 切列改变了有效长度"

    # 用小预算真实调用 row-chunk 分支，校验其行拼接不改变映射与可见范围。
    chunked = model.index_topk(layer, x_norm, q_lora, positions, packed_k, packed_scale,
                               (ks, ke), pack_slots, row_budget_bytes=1024)
    assert torch.equal(chunked[0], expected[0]), "row chunk 改变了 top-k 物理槽位"
    assert torch.equal(chunked[1], expected[1]), "row chunk 改变了有效长度"
    from agent_infer.runtime.engine.glm53_engine import Glm53Engine

    # 真正执行 Engine 的页表和窗口创建，避免手写 shape context 漏掉服务入口。
    engine = Glm53Engine.__new__(Glm53Engine)
    engine.config = {"page_size": 64}
    plan = SimpleNamespace(qo_indptr=[0, 2, 3])
    group = SimpleNamespace(indices=[0, 3, 1, 4], indptr=[0, 2, 4])
    ctx = SimpleNamespace(positions=torch.tensor([0, 1, 127], device="cuda",
                                                   dtype=torch.int32))
    engine.fill_visible(ctx, group, plan)
    assert ctx.request_indptr == plan.qo_indptr
    assert ctx.pack_starts == [0, 128, 256]
    expected_slots = (list(range(64)) + list(range(192, 256))
                      + list(range(64, 128)) + list(range(256, 320)))
    assert ctx.pack_slots.tolist() == expected_slots
    assert ctx.ks.tolist() == [0, 0, 128]
    assert ctx.ke.tolist() == [1, 2, 256]
    print("本 request 列切分与 row-chunk：物理槽位、padding、有效长度逐位相同")
    print("Engine 页表、请求行边界和窗口起点/终点：OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
