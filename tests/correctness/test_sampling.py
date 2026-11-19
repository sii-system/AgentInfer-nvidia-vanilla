import torch
import pytest

from agent_infer.kernels.sampling import sample

pytestmark = pytest.mark.gpu


def test_greedy_and_top_k_one_choose_maximum():
    logits = torch.full((128, 1024), -20.0, device="cuda")
    # 两个最大 logit 接近，即使按最低 temperature 缩放，随机采样仍可能选到次大值。
    logits[:, 0], logits[:, 1] = 0, 1e-6
    logits[64:, 1] = 1
    temperatures = torch.ones(128, device="cuda")
    top_k = torch.ones(128, device="cuda", dtype=torch.int32)
    temperatures[:64] = 0
    top_k[:64] = 0
    actual = sample(logits, temperatures, torch.ones(128, device="cuda"), top_k)
    torch.testing.assert_close(actual, logits.argmax(-1))


def test_top_p_limits_high_probability_support():
    logits = torch.full((128, 1024), float("-inf"), device="cuda")
    logits[:, :3] = torch.tensor([0.6, 0.3, 0.1], device="cuda").log()
    actual = sample(logits, torch.ones(128, device="cuda"), torch.full((128,), 0.5, device="cuda"),
                    torch.zeros(128, device="cuda", dtype=torch.int32))
    assert torch.all(actual == 0).item()


def test_sampling_stays_within_top_k():
    logits = torch.randn(128, 1024, device="cuda")
    actual = sample(logits, torch.full((128,), 0.8, device="cuda"),
                    torch.full((128,), 0.95, device="cuda"),
                    torch.full((128,), 8, device="cuda", dtype=torch.int32))
    choices = logits.topk(8, dim=-1).indices
    assert torch.all((choices == actual.unsqueeze(-1)).any(-1)).item()
