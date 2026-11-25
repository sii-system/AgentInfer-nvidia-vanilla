import msgpack
import pytest
import torch

from agent_infer._scheduler import ContinuousBatchScheduler
from agent_infer.kernels.speculative_sampling import SampledStep, rejection_sample, sample_step
from agent_infer.kernels.trace_replay import pack_verify_inputs
from agent_infer.runtime.engine.trace_replay import TraceReplay


pytestmark = pytest.mark.gpu


def cuda(values):
    return torch.tensor(values, device="cuda")


def test_sample_step_accepts_prefix_and_uses_correct_tail():
    draft = cuda([[3, 4, 5], [3, 4, 5], [3, 4, 5]])
    target = cuda([[9, 4, 5, 7], [3, 9, 5, 7], [3, 4, 5, 7]])
    logits = torch.nn.functional.one_hot(target, 16).float()
    result = sample_step(logits, draft_ids=draft)
    torch.testing.assert_close(result.tokens, cuda([[9, -1, -1, -1], [3, 9, -1, -1], [3, 4, 5, 7]]))
    assert result.lengths.tolist() == [1, 2, 4]
    assert result.next_tokens.tolist() == [9, 9, 7]

    forced = sample_step(logits, draft_ids=draft, accepted=cuda([2, 0, 1]))
    torch.testing.assert_close(forced.tokens, cuda([[3, 4, 5, -1], [3, -1, -1, -1], [3, 4, -1, -1]]))
    assert forced.lengths.tolist() == [3, 1, 2]
    assert forced.next_tokens.tolist() == [5, 3, 4]
    ordinary = sample_step(logits[:, 0].contiguous())
    assert ordinary.lengths is None and ordinary.next_tokens is ordinary.tokens
    torch.testing.assert_close(ordinary.tokens, target[:, 0])
    params = cuda([1.0] * 3), cuda([1.0] * 3), cuda([1] * 3).int()
    stochastic = sample_step(logits, *params, draft_ids=draft)
    torch.testing.assert_close(stochastic.tokens, result.tokens)
    torch.testing.assert_close(sample_step(logits[:, :1], *params, draft_ids=draft[:, :0]).tokens,
                               ordinary.tokens)


def test_rejection_sampling_emits_residual_and_bonus():
    rejected = 16
    draft = cuda([[3, 4]] * (rejected + 1))
    target = cuda([[3, 9, 7]] * rejected + [[3, 4, 7]])
    draft_probs = torch.nn.functional.one_hot(draft, 16).float()
    target_probs = torch.nn.functional.one_hot(target, 16).float()
    # 第二个候选必拒绝，减去重叠的 token 5 后，残差只支持 token 9。
    draft_probs[:-1, 1, 4], draft_probs[:-1, 1, 5] = 0.25, 0.75
    target_probs[:-1, 1, 9], target_probs[:-1, 1, 5] = 0.25, 0.75
    result = rejection_sample(draft, target_probs, draft_probs)
    assert result.tokens.tolist() == [[3, 9, -1]] * rejected + [[3, 4, 7]]
    assert result.lengths.tolist() == [2] * rejected + [3]
    assert result.next_tokens.tolist() == [9] * rejected + [7]


def test_pack_verify_stages_replay_without_publishing():
    tokens = [7, 11, 42, 77]
    config = {"trace_replay": {"max_output_tokens": 8}, "max_requests": 3}
    last = cuda([0, 0, 0])
    replay = TraceReplay(config, last, verify_width=4)
    replay.upload(0, tokens, [1, 3, 4])
    replay.upload(2, [8, 21, 22, 23, 24, 25, 26], [1, 5, 7])
    slots, draft, sampled = cuda([2, 0]), cuda([[31, 32, 33], [41, 42, 43]]), cuda([1, 2])
    replay.commit(slots, sampled, last)
    assert sampled.tolist() == [8, 7]
    verify = torch.empty((2, 4), device="cuda", dtype=torch.int64)
    staged = SampledStep.allocate(2, 4, verify.device)
    pack_verify_inputs(slots, last, draft, verify)
    replay.pack_verify(slots, last, draft, verify, staged, warmup=True)
    assert verify.tolist() == [[8, 31, 32, 33], [7, 41, 42, 43]]

    result = replay.pack_verify(slots, last, draft, verify, staged)
    verify_logits = torch.nn.functional.one_hot(cuda([[91, 92, 93, 94], [81, 82, 83, 84]]), 128).float()
    result = sample_step(verify_logits, draft_ids=verify[:, 1:].contiguous(), staged=result)
    assert result is staged
    assert verify.tolist() == [[8, 21, 22, 23], [7, 11, 42, 43]]
    assert result.tokens.tolist() == [[21, 22, 23, 24], [11, 42, -1, -1]]
    assert result.lengths.tolist() == [4, 2]
    assert last.tolist() == [7, 0, 8]
    last.index_copy_(0, slots, result.next_tokens)
    replay.pack_verify(slots, last, draft, verify, staged)
    assert verify.tolist() == [[24, 25, 32, 33], [42, 41, 42, 43]]
    assert staged.tokens.tolist() == [[25, 26, -1, -1], [77, -1, -1, -1]]
    assert staged.lengths.tolist() == [2, 1]
    assert staged.next_tokens.tolist() == [26, 77]

    # 普通入口仍可逐 token 消费同一条轨迹。
    plain = TraceReplay(config, last)
    plain.upload(0, tokens, [1, 3, 4])
    plain.commit(slots[1:], sampled[:1], last)
    plain.commit(slots[1:], sampled[1:], last)
    assert sampled.tolist() == tokens[:2]
    plain.close()
    replay.close()


def test_replay_mixes_with_normal_and_resets_reused_slot():
    config = {"trace_replay": {"max_output_tokens": 4}, "max_requests": 2}
    last = cuda([0, 0])
    replay = TraceReplay(config, last)
    scheduler = ContinuousBatchScheduler(8, 2, 2, 2, 8, 16, 99)

    def admit(uid, token, trace=None):
        envelope = {"kind": "submit", "api": {"uid": uid, "max_tokens": 1}, "tokens": [token]}
        if trace is not None:
            envelope["replay"] = {"output_ids": [trace], "step_offsets": [1]}
        replay.accept(scheduler, msgpack.packb(envelope))

    admit("replay", 7, 42)
    admit("normal", 8)
    plan = scheduler.next()
    sampled = cuda([9, 10])
    replay.commit(cuda(plan.sample_slots), sampled, last)
    assert sampled.tolist() == [42, 10]
    scheduler.finish(plan, sampled.tolist())

    # 两个槽位都复用，原 replay 槽须恢复普通提交。
    admit("normal-2", 13)
    admit("normal-3", 14)
    plan = scheduler.next()
    sampled = cuda([11, 12])
    replay.commit(cuda(plan.sample_slots), sampled, last)
    assert sampled.tolist() == [11, 12]
    scheduler.finish(plan, sampled.tolist())
    replay.close()
