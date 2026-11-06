import torch
import pytest

from agent_infer.kernels.sampling import sample

pytestmark = pytest.mark.gpu


def test_greedy_and_top_k_one_choose_maximum():
    logits = torch.randn(32, 1024, device="cuda")
    temperatures = torch.ones(32, device="cuda")
    temperatures[:16] = 0
    actual = sample(logits, temperatures, torch.ones(32, device="cuda"),
                    torch.ones(32, device="cuda", dtype=torch.int32))
    torch.testing.assert_close(actual, logits.argmax(-1))


def test_top_p_limits_high_probability_support():
    logits = torch.zeros(32, 1024, device="cuda")
    logits[:, 0] = 20
    actual = sample(logits, torch.ones(32, device="cuda"), torch.full((32,), 0.8, device="cuda"),
                    torch.zeros(32, device="cuda", dtype=torch.int32))
    assert torch.all(actual == 0).item()


def test_sampling_stays_within_top_k():
    logits = torch.randn(128, 1024, device="cuda")
    actual = sample(logits, torch.full((128,), 0.8, device="cuda"),
                    torch.full((128,), 0.95, device="cuda"),
                    torch.full((128,), 8, device="cuda", dtype=torch.int32))
    choices = logits.topk(8, dim=-1).indices
    assert torch.all((choices == actual.unsqueeze(-1)).any(-1)).item()
