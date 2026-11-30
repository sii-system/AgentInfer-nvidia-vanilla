"""单步 MTP 批量化的 CPU 等价性测试（不需要 GPU / checkpoint）。

用确定性的 mock 采样器，把「新的批量化 _sample_spec」与「旧的逐请求实现」
放在同一组多请求输入上跑，比较 draft、接受位、回滚页与输出 token。
覆盖：不同接受前缀、EOS、额度用尽、非零 rank 广播、非连续物理页。
"""

from types import SimpleNamespace

import pytest
import torch

from agent_infer.runtime.engine import glm53_engine
from agent_infer.runtime.engine.glm53_engine import Glm53Engine
from agent_infer.runtime.engine.glm53_mtp_batch import (
    accepted_rows, draft_metadata, needs_draft_mask, row_offsets)


def _one_hot(token, vocab, scale=10.0):
    logits = torch.full((vocab,), -scale, dtype=torch.float32)
    logits[token] = scale
    return logits


def _cpu_sample(logits, temperatures, top_p, top_k):
    # 确定性 mock：greedy 与温度采样都取 argmax，两条路径共用同一规则。
    return logits.argmax(-1).to(torch.int64)


def _cpu_sample_step(logits, temperatures=None, top_p=None, top_k=None, *,
                     draft_ids=None, accepted=None, staged=None):
    if draft_ids is None or draft_ids.shape[1] == 0:
        tokens = logits.argmax(-1) if temperatures is None else _cpu_sample(
            logits, temperatures, top_p, top_k)
        return SimpleNamespace(tokens=tokens, lengths=None, next_tokens=tokens)
    batch, candidates = draft_ids.shape
    width = candidates + 1
    target = (logits.argmax(-1) if temperatures is None else
              _cpu_sample(logits.flatten(0, 1), temperatures.repeat_interleave(width),
                          top_p.repeat_interleave(width), top_k.repeat_interleave(width)
                          ).view(batch, width))
    tokens = torch.full((batch, width), -1, dtype=torch.int64)
    lengths = torch.empty(batch, dtype=torch.int32)
    nexts = torch.empty(batch, dtype=torch.int64)
    for r in range(batch):
        count = 1
        for i in range(candidates):
            if int(draft_ids[r, i]) != int(target[r, i]):
                break
            count += 1
        for i in range(count):
            tokens[r, i] = draft_ids[r, i] if i < count - 1 else target[r, i]
        lengths[r] = count
        nexts[r] = tokens[r, count - 1]
    return SimpleNamespace(tokens=tokens, lengths=lengths, next_tokens=nexts)


def _cpu_rejection_sample(draft_ids, target_probs, draft_probs):
    batch, candidates = draft_ids.shape
    width = candidates + 1
    tokens = torch.full((batch, width), -1, dtype=torch.int64)
    lengths = torch.empty(batch, dtype=torch.int32)
    nexts = torch.empty(batch, dtype=torch.int64)
    for r in range(batch):
        accepted = 0
        for i in range(candidates):
            token = int(draft_ids[r, i])
            if float(target_probs[r, i, token]) >= float(draft_probs[r, i, token]):
                tokens[r, i] = token
                accepted += 1
            else:
                residual = (target_probs[r, i] - draft_probs[r, i]).clamp_min(0)
                tokens[r, i] = int(residual.argmax())
                break
        if accepted == candidates:
            tokens[r, candidates] = int(target_probs[r, candidates].argmax())
            nexts[r] = tokens[r, candidates]
            lengths[r] = candidates + 1
        else:
            nexts[r] = tokens[r, accepted]
            lengths[r] = accepted + 1
    return SimpleNamespace(tokens=tokens, lengths=lengths, next_tokens=nexts)


class _MockModel:
    mtp_layer = object()

    def __init__(self, vocab):
        self.vocab = vocab
        self.records = []

    def mtp_forward(self, x_last, next_ids, ctx, *_):
        self.records.append((ctx.positions.tolist(), ctx.write_rows.tolist(),
                             ctx.ks.tolist(), ctx.ke.tolist()))
        logits = torch.stack([_one_hot((int(t) + 1) % self.vocab, self.vocab)
                              for t in next_ids])
        return logits

    def mtp_prime(self, *args):
        raise AssertionError("decode 批次不应调用 mtp_prime")


def _make_engine(vocab):
    engine = Glm53Engine.__new__(Glm53Engine)
    engine.config = {"model_config": {"eos_token_id": [3]}}
    engine.speculative_width, engine.rank, engine.world = 2, 0, 1
    engine.dcp, engine.group = None, None
    engine.latent, engine.index_k, engine.index_scale = (), (), ()
    engine.last_sampled_tokens = torch.zeros(8, dtype=torch.int64)
    engine.last_draft_tokens = torch.zeros((8, 1), dtype=torch.int64)
    engine.last_draft_logits = [None] * 8
    engine.model = _MockModel(vocab)
    return engine


def _make_ctx():
    vocab = 16
    # 4 个请求：接受 2 / 拒绝 1 / EOS / 额度用尽；物理页 stride=3 非连续。
    widths = [2, 2, 1, 2]
    sample_rows = [0, 1, 2, 3, 4, 5, 6]
    logits = torch.stack([
        _one_hot(5, vocab),   # req0 row0：与草稿 5 相同 → 接受
        _one_hot(7, vocab),   # req0 row1：bonus
        _one_hot(9, vocab),   # req1 row0：草稿 3 被拒 → residual 9
        _one_hot(9, vocab),   # req1 row1
        _one_hot(3, vocab),   # req2：EOS
        _one_hot(11, vocab),  # req3：额度用尽
        _one_hot(11, vocab),  # req3
    ])
    # 纯 decode 批次：实际行号就是 packed 行号，qo_indptr 与 sample_rows 同空间。
    positions = torch.arange(7, dtype=torch.int64)
    ks = torch.tensor([0, 0, 100, 100, 200, 300, 300], dtype=torch.int32)
    pack_slots = (torch.arange(400, dtype=torch.int32) * 3 + 5)  # 非连续物理页
    ctx = SimpleNamespace(
        logits=logits,
        hidden=torch.zeros((50, 4), dtype=torch.float32),
        positions=positions,
        ks=ks,
        ke=ks + positions.to(torch.int32) + 1,
        pack_slots=pack_slots,
        sample_rows=torch.tensor(sample_rows, dtype=torch.int64),
        sample_slots=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
        cpu_sampled=torch.empty(7, dtype=torch.int64),
        speculative_widths=widths,
        is_target_verify=True,
        plan=SimpleNamespace(
            sample_slots=[0, 1, 2, 3], sample_rows=sample_rows,
            tokens=[-1] * 7, qo_indptr=[0, 2, 4, 5, 7],
            temperature=[0.0, 1.0, 1.0, 1.0], top_p=[1.0] * 4, top_k=[0] * 4,
            sample_max_reached=[False, False, False, True]),
    )
    return ctx


def _seed_drafts(engine):
    engine.last_draft_tokens[0, 0] = 5    # req0：命中 target row0
    engine.last_draft_tokens[1, 0] = 3    # req1：被拒
    engine.last_draft_tokens[2, 0] = 0    # req2：width1 不用
    engine.last_draft_tokens[3, 0] = 11   # req3：额度用尽不用
    engine.last_draft_logits[1] = _one_hot(3, 16)[None, :]
    engine.last_draft_logits[3] = _one_hot(11, 16)[None, :]


def _reference_sample_spec(engine, ctx):
    """旧逐请求实现（CPU mock 采样器），作为等价性基线。"""
    from agent_infer.runtime.engine.glm53_mtp_batch import row_offsets
    sampled, next_tokens, accepted, temperatures, lengths = [], [], [], [], []
    offset = 0
    for index, (slot, width) in enumerate(zip(ctx.plan.sample_slots, ctx.speculative_widths)):
        rows = ctx.sample_rows[offset:offset + width]
        logits = ctx.logits[offset:offset + width]
        temperature = ctx.plan.temperature[index]
        top_p, top_k = ctx.plan.top_p[index], ctx.plan.top_k[index]
        temperatures.append(temperature)
        if temperature == 0:
            target = logits.argmax(-1)
            count = 1
            for i in range(width - 1):
                if int(target[i]) != int(engine.last_draft_tokens[slot, i]):
                    break
                count += 1
            tokens = []
            for i in range(count):
                tokens.append(int(engine.last_draft_tokens[slot, i])
                              if i < count - 1 and i < width - 1 else int(target[i]))
            tokens += [-1] * (width - len(tokens))
            sampled.extend(tokens)
            next_tokens.append(tokens[count - 1])
            length = count
        elif width == 1:
            next_token = _cpu_sample(logits, torch.tensor([temperature]),
                                     torch.tensor([top_p]), torch.tensor([top_k], dtype=torch.int32))
            sampled.append(int(next_token[0]))
            next_tokens.append(int(next_token[0]))
            length = 1
        else:
            draft_logits = engine.last_draft_logits[slot][:width - 1]
            target_probs = torch.softmax(logits / max(temperature, 1e-5), -1).unsqueeze(0)
            draft_probs = torch.softmax(draft_logits / max(temperature, 1e-5), -1).unsqueeze(0)
            draft_ids = engine.last_draft_tokens[slot, :width - 1].unsqueeze(0)
            result = _cpu_rejection_sample(draft_ids, target_probs, draft_probs)
            tokens = result.tokens[0].to(torch.int64)
            length = int(result.lengths[0])
            sampled.extend(tokens.tolist() + [-1] * (width - len(tokens)))
            next_tokens.append(int(tokens[length - 1]))
        accepted.append(int(rows[length - 1]))
        lengths.append(length)
        offset += width
    next_tensor = torch.tensor(next_tokens, dtype=torch.int64)
    engine.commit_sampled(ctx, next_tensor)
    eos = set(engine.config["model_config"]["eos_token_id"])
    limits = ctx.plan.sample_max_reached
    for index, (slot, row) in enumerate(zip(ctx.plan.sample_slots, accepted)):
        if int(next_tensor[index]) in eos or (limits[index] and lengths[index] >= ctx.speculative_widths[index]):
            continue
        engine._prime_mtp(ctx, row)
        draft_ctx = engine._draft_context(ctx, row)
        draft = engine.model.mtp_forward(ctx.hidden[row:row + 1],
                                         next_tensor[index:index + 1], draft_ctx, (), (), ())
        engine.last_draft_logits[slot] = draft
        draft_token = draft.argmax(-1) if temperatures[index] == 0 else _cpu_sample(
            draft, torch.tensor([temperatures[index]]), torch.tensor([1.0]),
            torch.tensor([0], dtype=torch.int32))
        engine.last_draft_tokens[slot, 0] = draft_token[0]
    ctx.cpu_sampled.copy_(torch.tensor(sampled, dtype=torch.int64))
    return sampled


def test_helper_offsets_and_noncontiguous_pages():
    assert row_offsets([2, 2, 1, 2]) == [0, 2, 4, 5, 7]
    positions = torch.arange(50, dtype=torch.int64)
    ks = torch.zeros(50, dtype=torch.int32)
    ks[10:12] = 0
    ks[20:22] = 8
    pack_slots = torch.arange(50, dtype=torch.int32) * 3 + 5
    rows = torch.tensor([11, 20], dtype=torch.int64)
    pos, k, ke, write = draft_metadata(positions, ks, pack_slots, rows)
    assert pos.tolist() == [12, 21]
    assert k.tolist() == [0, 8]
    assert ke.tolist() == [13, 30]
    # 物理页 stride=3：slot_index=12/29 → 41/92，而不是 write_rows+1。
    assert write.tolist() == [41, 92]

    lengths = torch.tensor([2, 1], dtype=torch.int64)
    sample_rows = torch.tensor([10, 11, 20, 21], dtype=torch.int64)
    assert accepted_rows([0, 2, 4], lengths, sample_rows).tolist() == [11, 20]


def test_needs_draft_mask_eos_and_limit():
    next_tokens = torch.tensor([7, 9, 3, 11], dtype=torch.int64)
    lengths = torch.tensor([2, 1, 1, 2], dtype=torch.int64)
    widths = [2, 2, 1, 2]
    limits = [False, False, False, True]
    mask = needs_draft_mask(next_tokens, lengths, widths, limits, [3])
    assert mask.tolist() == [True, True, False, False]


def _flatten_records(records):
    flat = []
    for positions, writes, ks, kes in records:
        for p, w, k, ke in zip(positions, writes, ks, kes):
            flat.append((p, w, k, ke))
    return sorted(flat)


def test_batched_matches_reference_per_request():
    vocab = 16
    ref_engine = _make_engine(vocab)
    _seed_drafts(ref_engine)
    ref_ctx = _make_ctx()
    ref_sampled = _reference_sample_spec(ref_engine, ref_ctx)
    ref_next = ref_engine.last_sampled_tokens[:4].tolist()
    ref_drafts = ref_engine.last_draft_tokens[:4].tolist()
    ref_records = sorted(ref_engine.model.records)

    bat_engine = _make_engine(vocab)
    _seed_drafts(bat_engine)
    bat_ctx = _make_ctx()

    old_sample = glm53_engine.sample
    import agent_infer.kernels.speculative_sampling as spec
    old_rej, old_step = spec.rejection_sample, spec.sample_step
    glm53_engine.sample = _cpu_sample
    spec.rejection_sample, spec.sample_step = _cpu_rejection_sample, _cpu_sample_step
    try:
        bat_engine._sample_spec(bat_ctx)
    finally:
        glm53_engine.sample = old_sample
        spec.rejection_sample, spec.sample_step = old_rej, old_step

    assert bat_ctx.cpu_sampled.tolist() == ref_sampled == [5, 7, 9, -1, 3, 11, 11]
    assert bat_engine.last_sampled_tokens[:4].tolist() == ref_next == [7, 9, 3, 11]
    assert bat_engine.last_draft_tokens[:4].tolist() == ref_drafts
    # 只有 req0/req1 需要草稿；draft 位置/写地址/可见窗口逐请求一致。
    assert _flatten_records(bat_engine.model.records) == _flatten_records(ref_records)
    assert len(bat_engine.model.records) == 1 and len(ref_engine.model.records) == 2


def test_nonzero_rank_uses_broadcast_next_for_eos(monkeypatch):
    engine = Glm53Engine.__new__(Glm53Engine)
    engine.config = {"model_config": {"eos_token_id": [15]}}
    engine.speculative_width, engine.rank, engine.world = 2, 1, 4
    engine.dcp, engine.group = None, None
    engine.latent, engine.index_k, engine.index_scale = (), (), ()
    engine.last_sampled_tokens = torch.zeros(1, dtype=torch.int64)
    engine.last_draft_tokens = torch.zeros((1, 1), dtype=torch.int64)
    engine.last_draft_logits = [None]
    engine.model = _MockModel(16)
    calls = []

    def broadcast(tensor, **kwargs):
        calls.append(tensor.dtype)
        if len(calls) == 1:
            assert tensor.dtype == torch.int64
            tensor.fill_(15)  # rank0 的 next 是 EOS
        else:
            tensor.fill_(13)

    monkeypatch.setattr(glm53_engine.dist, "broadcast", broadcast)
    ctx = SimpleNamespace(
        logits=torch.full((1, 16), -1000.0),
        hidden=torch.zeros((1, 4), dtype=torch.float32),
        positions=torch.tensor([0], dtype=torch.int64),
        ks=torch.zeros(1, dtype=torch.int32),
        ke=torch.ones(1, dtype=torch.int32),
        pack_slots=torch.arange(8, dtype=torch.int32),
        sample_rows=torch.tensor([0], dtype=torch.int64),
        sample_slots=torch.tensor([0], dtype=torch.int64),
        cpu_sampled=torch.zeros(1, dtype=torch.int64),
        speculative_widths=[1], is_target_verify=False,
        plan=SimpleNamespace(sample_slots=[0], sample_rows=[0], tokens=[0],
                             qo_indptr=[0, 1], temperature=[1.0], top_p=[1.0],
                             top_k=[0], sample_max_reached=[False]))
    old_sample = glm53_engine.sample
    glm53_engine.sample = _cpu_sample
    try:
        engine._sample_spec(ctx)
    finally:
        glm53_engine.sample = old_sample
    # 非 0 rank 不能按占位 token 额外构造草稿；next 用广播后的 EOS。
    assert engine.model.records == []
    assert int(engine.last_sampled_tokens[0]) == 15


def test_replace_tokens_batches_drafts():
    engine = Glm53Engine.__new__(Glm53Engine)
    engine.speculative_width = 2
    engine.last_sampled_tokens = torch.tensor([7, 9, 11], dtype=torch.int64)
    engine.last_draft_tokens = torch.tensor([[21], [22], [23]], dtype=torch.int64)
    ctx = SimpleNamespace(
        tokens=torch.tensor([-1, -1, -1, -1, 5], dtype=torch.int64),
        sources=torch.tensor([0, 0, 1, 2, 2], dtype=torch.int64),
        speculative_widths=[2, 1, 2],
        plan=SimpleNamespace(sample_slots=[0, 1, 2], sample_rows=[0, 1, 2, 3, 4]))
    out = engine.replace_tokens(ctx)
    # req0 width2 → 行0 主 token、行1 草稿；req1 width1 → 行2 主 token；
    # req2 width2 → 行3 主 token、行4 草稿。
    assert out.tolist() == [7, 21, 9, 11, 23]


def test_width1_temperature_forwards_top_p_top_k(monkeypatch):
    """宽度 1 的温度采样也必须携带请求自己的 top_p/top_k。"""
    engine = Glm53Engine.__new__(Glm53Engine)
    engine.config = {"model_config": {"eos_token_id": [15]}}
    engine.speculative_width, engine.rank, engine.world, engine.dcp = 2, 0, 1, None
    engine.latent, engine.index_k, engine.index_scale = (), (), ()
    engine.last_sampled_tokens = torch.zeros(1, dtype=torch.int64)
    engine.last_draft_tokens = torch.zeros((1, 1), dtype=torch.int64)
    engine.last_draft_logits = [None]
    engine.model = _MockModel(16)
    captured = {}

    def sample_with_params(logits, temperature, top_p, top_k):
        captured["top_p"] = top_p.clone()
        captured["top_k"] = top_k.clone()
        return torch.tensor([3], dtype=torch.int64)

    monkeypatch.setattr(glm53_engine, "sample", sample_with_params)
    ctx = SimpleNamespace(
        logits=torch.full((1, 16), -1000.0),
        hidden=torch.zeros((1, 4), dtype=torch.float32),
        positions=torch.tensor([0], dtype=torch.int64),
        ks=torch.zeros(1, dtype=torch.int32),
        ke=torch.ones(1, dtype=torch.int32),
        pack_slots=torch.arange(8, dtype=torch.int32),
        sample_rows=torch.tensor([0], dtype=torch.int64),
        sample_slots=torch.tensor([0], dtype=torch.int64),
        cpu_sampled=torch.empty(1, dtype=torch.int64),
        speculative_widths=[1], is_target_verify=False,
        plan=SimpleNamespace(sample_slots=[0], sample_rows=[0], tokens=[0],
                             qo_indptr=[0, 1], temperature=[0.7], top_p=[0.5],
                             top_k=[12], sample_max_reached=[True]))
    engine._sample_spec(ctx)
    assert torch.equal(captured["top_p"], torch.tensor([0.5]))
    assert torch.equal(captured["top_k"], torch.tensor([12], dtype=torch.int32))


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
