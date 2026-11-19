from typing import NamedTuple

import flashinfer
import torch
import triton
import triton.language as tl

from agent_infer.kernels.sampling import sample


class SampledStep(NamedTuple):
    tokens: torch.Tensor
    lengths: torch.Tensor | None
    next_tokens: torch.Tensor

    @staticmethod
    def allocate(batch, width, device, dtype=torch.int64):
        return SampledStep(torch.empty((batch, width), device=device, dtype=dtype),
                           torch.empty(batch, device=device, dtype=torch.int32),
                           torch.empty(batch, device=device, dtype=dtype))


@triton.jit
def _finish_step(Draft, Target, Accepted, Tokens, Lengths, Next,
                 WIDTH: tl.constexpr, BLOCK: tl.constexpr, FORCE: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    draft = tl.load(Draft + row * (WIDTH - 1) + i, i < WIDTH - 1, -1)
    if FORCE:
        accepted = tl.load(Accepted + row)
        tl.device_assert((accepted >= 0) & (accepted < WIDTH), "接受数超过验证宽度")
    else:
        target = tl.load(Target + row * WIDTH + i, i < WIDTH - 1, -1)
        accepted = tl.min(tl.where((i < WIDTH - 1) & (draft != target), i, WIDTH - 1), 0)
    tail = tl.load(Target + row * WIDTH + accepted)
    tokens = tl.where(i < accepted, draft, tl.where(i == accepted, tail, -1))
    tl.store(Tokens + row * WIDTH + i, tokens, i < WIDTH)
    tl.store(Lengths + row, accepted + 1)
    tl.store(Next + row, tail)


def sample_step(logits, temperatures=None, top_p=None, top_k=None, *, draft_ids=None,
                accepted=None, staged=None):
    if draft_ids is None or draft_ids.shape[1] == 0:
        if logits.ndim == 3:
            assert logits.shape[1] == 1
            logits = logits[:, 0]
        assert logits.ndim == 2 and accepted is None and staged is None
        tokens = logits.argmax(-1) if temperatures is None else sample(logits, temperatures, top_p, top_k)
        return SampledStep(tokens, None, tokens)
    batch, candidates = draft_ids.shape
    width = candidates + 1
    assert candidates > 0 and logits.ndim == 3 and logits.shape[:2] == (batch, width)
    assert draft_ids.is_contiguous()
    assert accepted is None or (accepted.shape == (batch,) and accepted.is_contiguous())
    if temperatures is None:
        target = logits.argmax(-1)
    else:
        # 每行从 target 分布独立采样，首个不匹配位置提供纠正 token。
        params = [value.repeat_interleave(width) for value in (temperatures, top_p, top_k)]
        target = sample(logits.flatten(0, 1), *params).view(batch, width)
    result = SampledStep.allocate(batch, width, logits.device)
    if batch:
        _finish_step[(batch,)](
            draft_ids, target, accepted, *result, width, triton.next_power_of_2(width),
            accepted is not None, num_warps=1, debug=accepted is not None)
    return result if staged is None else staged


def rejection_sample(draft_ids, target_probs, draft_probs, *, staged=None):
    # 后端提供应用采样参数后的分布；FlashInfer 在首个拒绝位置采样残差分布。
    tokens, _, accepted = flashinfer.sampling.chain_speculative_sampling(
        draft_probs, draft_ids.to(torch.int32), target_probs)
    next_tokens = tokens.gather(1, accepted.to(torch.int64).unsqueeze(1)).squeeze(1)
    result = SampledStep(tokens, accepted + 1, next_tokens)
    return result if staged is None else staged
