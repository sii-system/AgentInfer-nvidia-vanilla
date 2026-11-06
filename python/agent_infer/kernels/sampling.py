import torch
import flashinfer


def sample(logits, temperatures, top_p, top_k):
    # 同 batch 支持不同采样参数：temperature=0 选 greedy，top_k=0 表示不截断。
    greedy = logits.argmax(-1)
    scaled = logits.float() / temperatures.clamp_min(1e-5).unsqueeze(-1)
    probabilities = torch.softmax(scaled, -1)
    k = torch.where(top_k > 0, top_k, logits.shape[-1]).to(torch.int32)
    sampled = flashinfer.sampling.top_k_top_p_sampling_from_probs(
        probabilities, top_k=k, top_p=top_p)
    return torch.where(temperatures == 0, greedy, sampled).to(torch.int64)
