"""MTP 服务的轻量契约测试（不需要 checkpoint 或 GPU）。

只检查 draft 上下文的真实行元数据、PP 回传和接受回滚后的 next token。
不让 fake logits 代替真实模型数值测试。
"""

from types import SimpleNamespace

import pytest
import torch

from agent_infer.models.glm53_model import Glm53Model
from agent_infer.runtime.engine.glm53_engine import Glm53Engine


def test_draft_context_restores_single_row_metadata():
    engine = Glm53Engine.__new__(Glm53Engine)
    engine.dcp = None
    pos = torch.arange(5, dtype=torch.int32)
    ctx = SimpleNamespace(
        positions=pos, write_rows=pos.long(), ks=torch.arange(5, dtype=torch.int32) * 2,
        ke=torch.arange(5, dtype=torch.int32) * 2 + 8,
        pack_slots=torch.arange(16, dtype=torch.int32),
        request_indptr=[0, 5], pack_starts=[0, 16])
    draft = engine._draft_context(ctx, 3)
    assert draft.positions.tolist() == [4]
    assert draft.ks.tolist() == [6] and draft.ke.tolist() == [11]
    assert draft.write_rows.tolist() == [10]
    assert draft.sample_rows.tolist() == [0]
    assert draft.request_indptr == (0, 1)
    assert draft.pack_starts == (0, 16)
    assert draft.pack_slots.tolist() == list(range(16))


@pytest.mark.parametrize("sampled,expected", [
    ([12, -1, 23], [12, 23]),       # 拒绝后使用修正 token，保持下一轮的物理位置
    ([12, 13, 23], [13, 23]),       # 接受后使用 bonus token
    ([-1], None),                   # 缺首 token 不能传播到下一轮
])
def test_pp_next_token_reconstruction(sampled, expected):
    plan = SimpleNamespace(speculative_widths=[2, 1] if len(sampled) == 3 else [1])
    if expected is None:
        with pytest.raises(AssertionError):
            Glm53Engine.next_tokens_from_spec(plan, sampled)
    else:
        assert Glm53Engine.next_tokens_from_spec(plan, sampled) == expected


def test_prime_context_slices_prompt_once_and_never_slices_decode():
    engine = Glm53Engine.__new__(Glm53Engine)
    engine.latent, engine.index_k, engine.index_scale = (), (), ()
    rows = 5
    positions = torch.arange(rows, dtype=torch.int32)
    ctx = SimpleNamespace(
        positions=positions, write_rows=positions.long(),
        ks=torch.arange(rows, dtype=torch.int32) * 2,
        ke=torch.arange(rows, dtype=torch.int32) * 2 + 8,
        plan=SimpleNamespace(qo_indptr=[0, rows], tokens=[7, 8, 9, 10, 11]),
        hidden=torch.zeros(rows, 2), tokens=torch.arange(rows))

    class Model:
        def __init__(self):
            self.calls = 0
            self.records = []

        def mtp_prime(self, hidden, tokens, prime, *_):
            self.calls += 1
            self.records.append((prime.positions.tolist(), prime.ks.tolist(), prime.ke.tolist(),
                                 prime.write_rows.tolist()))

    engine.model = Model()
    engine._prime_mtp(ctx, rows - 1)
    assert engine.model.calls == 1
    assert engine.model.records == [(
        list(range(5)), [0, 2, 4, 6, 8], [8, 10, 12, 14, 16], [0, 1, 2, 3, 4])]

    ctx.plan = SimpleNamespace(qo_indptr=[0, 2], tokens=[-1, 0])
    ctx.positions = torch.tensor([6, 7], dtype=torch.int32)
    engine._prime_mtp(ctx, 0)

    ctx.plan = SimpleNamespace(qo_indptr=[0, 3, 5], tokens=[7, 8, 9, 7, 8])
    ctx.ks = torch.tensor([64, 64, 64, 128, 128], dtype=torch.int32)
    ctx.ke = ctx.ks + torch.tensor([1, 2, 3, 1, 2], dtype=torch.int32)
    ctx.hidden = torch.zeros(5, 2)
    ctx.tokens = torch.arange(5)

    ctx.positions = positions.clone()
    engine._prime_mtp(ctx, 2)
    engine._prime_mtp(ctx, 4)
    assert engine.model.records[1:] == [
        ([0, 1, 2], [64, 64, 64], [65, 66, 67], [0, 1, 2]),
        ([3, 4], [128, 128], [129, 130], [3, 4]),
    ]


@pytest.mark.gpu
def test_temperature_verify_and_next_draft():
    engine = Glm53Engine.__new__(Glm53Engine)
    engine.config = {"model_config": {"eos_token_id": [3]}}
    engine.speculative_width, engine.rank, engine.world, engine.dcp = 2, 0, 1, None
    engine.latent, engine.index_k, engine.index_scale = (), (), ()
    engine.last_sampled_tokens = torch.zeros(1, dtype=torch.int64, device="cuda")
    engine.last_draft_tokens = torch.tensor([[13]], device="cuda")
    # 固定 draft 与强采样 distribution，避免近似 one-hot 引发比例采样歧义。
    draft_logits = torch.full((16,), -1000.0, device="cuda")
    draft_logits[13] = 1000.0
    engine.last_draft_logits = [draft_logits[None, :]]

    class Model:
        mtp_layer = object()

        def mtp_forward(self, *args):
            return draft_logits[None, :]

    engine.model = Model()
    ctx = SimpleNamespace(
        logits=torch.nn.functional.one_hot(
            torch.tensor([13, 14], device="cuda"), 16).float() * 14.0,
        hidden=torch.zeros((2, 4), dtype=torch.bfloat16, device="cuda"),
        tokens=torch.tensor([12089, 13], device="cuda"),
        positions=torch.tensor([5, 6], dtype=torch.int64),
        write_rows=torch.tensor([5, 6], dtype=torch.int64),
        ks=torch.tensor([0, 0], dtype=torch.int32, device="cuda"),
        ke=torch.tensor([6, 7], dtype=torch.int32, device="cuda"),
        pack_slots=torch.arange(8, dtype=torch.int32, device="cuda"),
        request_indptr=[0, 2], pack_starts=[0, 8],
        sample_rows=torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
        sample_slots=torch.tensor([0], dtype=torch.int64, device="cuda"),
        cpu_sampled=torch.zeros(2, dtype=torch.int64),
        speculative_widths=[2], greedy=False,
        plan=SimpleNamespace(sample_slots=[0], tokens=[-1, -1],
                             positions=[5, 6], qo_indptr=[0, 2],
                             temperature=[1.0], top_p=[1.0], top_k=[0],
                             sample_max_reached=[False]))
    engine._sample_spec(ctx)
    assert ctx.cpu_sampled.tolist() == [13, 14]
    assert int(engine.last_draft_tokens[0, 0]) == 13
    assert int(engine.last_sampled_tokens[0]) == 14


@pytest.mark.gpu
def test_mtp_prime_uses_physical_write_rows():
    model = Glm53Model.__new__(Glm53Model)
    model.config = {"num_hidden_layers": 78}
    model.mtp_layer = SimpleNamespace(
        enorm=None, hnorm=None, eh_proj=torch.eye(2, 5, device="cuda", dtype=torch.bfloat16))
    model.embed = lambda tokens: tokens.unsqueeze(-1).to(torch.bfloat16)
    model.norm = lambda x, weight: x
    model.mtp_carry = lambda: 0
    records = []

    def forward_layers(hidden, ctx, *_):
        records.append(ctx)
        return hidden, (None, None, 0)

    model.forward_layers = forward_layers
    hidden = torch.zeros((3, 4), device="cuda", dtype=torch.bfloat16)
    ctx = SimpleNamespace(
        positions=torch.tensor([10, 11, 12], device="cuda"),
        write_rows=torch.tensor([64, 65, 128], device="cuda"),
        pack_slots=torch.arange(192, dtype=torch.int32, device="cuda"),
        ks=torch.zeros(3, dtype=torch.int32, device="cuda"),
        ke=torch.tensor([11, 12, 13], device="cuda"),
        sample_rows=torch.tensor([2], device="cuda"))
    model.mtp_prime(hidden, torch.tensor([7, 8, 9], device="cuda"), ctx, (), (), ())
    assert len(records) == 1
    # 逻辑 RoPE 位置不等于物理页号：这里的 [1, 2] 对应 [65, 128]。
    assert records[0].positions.tolist() == [11, 12]
    assert records[0].write_rows.tolist() == [65, 128]


@pytest.mark.gpu
def test_nonzero_rank_uses_broadcast_eos_and_dtype(monkeypatch):
    from agent_infer.runtime.engine import glm53_engine

    engine = Glm53Engine.__new__(Glm53Engine)
    engine.config = {"model_config": {"eos_token_id": [15]}}
    engine.speculative_width, engine.rank, engine.world = 2, 1, 4
    engine.dcp, engine.group = None, None
    engine.latent, engine.index_k, engine.index_scale = (), (), ()
    engine.last_sampled_tokens = torch.zeros(1, dtype=torch.int64, device="cuda")
    engine.last_draft_tokens = torch.zeros((1, 1), dtype=torch.int64, device="cuda")
    engine.last_draft_logits = [None]
    draft_logits = torch.full((16,), -1000.0, device="cuda")
    draft_logits[13] = 1000.0
    called = []

    class Model:
        mtp_layer = object()

        def mtp_forward(self, *args):
            called.append(1)
            return draft_logits[None, :]

    engine.model = Model()
    ctx = SimpleNamespace(
        logits=torch.full((1, 16), -1000.0, device="cuda"),
        hidden=torch.zeros((1, 4), dtype=torch.bfloat16, device="cuda"),
        tokens=torch.tensor([0], device="cuda"),
        positions=torch.tensor([0], dtype=torch.int64),
        write_rows=torch.tensor([0], dtype=torch.int64),
        ks=torch.zeros(1, dtype=torch.int32, device="cuda"),
        ke=torch.ones(1, dtype=torch.int32, device="cuda"),
        pack_slots=torch.arange(8, dtype=torch.int32, device="cuda"),
        request_indptr=[0, 1], pack_starts=[0, 8],
        sample_rows=torch.tensor([0], dtype=torch.int64, device="cuda"),
        sample_slots=torch.tensor([0], dtype=torch.int64, device="cuda"),
        cpu_sampled=torch.zeros(1, dtype=torch.int64),
        speculative_widths=[1], greedy=False,
        plan=SimpleNamespace(sample_slots=[0], tokens=[0], positions=[0],
                             qo_indptr=[0, 1], temperature=[1.0], top_p=[1.0],
                             top_k=[0], sample_max_reached=[False]))
    calls = []

    def broadcast(tensor, **kwargs):
        calls.append(tensor.dtype)
        if len(calls) == 1:
            # chain output 在广播之前必须是 int64；随后 rank0 的 EOS 必须主导。
            assert tensor.dtype == torch.int64
            tensor.fill_(15)
        elif len(calls) == 2:
            tensor.fill_(1)
        else:
            tensor.fill_(13)

    monkeypatch.setattr(glm53_engine.dist, "broadcast", broadcast)
    engine._sample_spec(ctx)
    # 非 0 rank 的 cpu_sampled 本来就是占位，不作为 HTTP 结果返回；
    # 必须以广播后的 GPU 值判断 EOS，而不是扩大同步开销来统一所有 CPU 占位数组。
    assert not called, "非 0 rank 不能按占位 token=0 额外调用草稿"
    assert int(engine.last_sampled_tokens[0]) == 15


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
