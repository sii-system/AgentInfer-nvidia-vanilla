# DCP 的部署前提（按权重显存推算，已核对）
#
# DCP 只切 KV 缓存与序列维，不切模型权重，因此每卡权重由 TP 宽度单独决定：
#   TP8 x CP2 = 16 卡，每卡 88.0 GiB   ← 可行
#   TP4 x CP2 =  8 卡，每卡 175.9 GiB  ← 超过 H200 的 141 GiB，装不下
#
# 也就是说在 8xH200 上 GLM-5.3 无法部署 DCP：8 卡只能做到 TP8 且 CP=1。
# 这与 PP 不同——PP 切层，每卡权重 = 总权重 / 总卡数，所以 PP2xTP4 在 8 卡上
# 每卡仍是 88 GiB。
#
# 本文件验证的是 DCP 的数值正确性（切分与 LSE 合并），与部署规模无关。

import torch
import flashinfer

from agent_infer.models.glm53_model import Glm53Model

# DCP 的最小数值验证：把同一条 KV 序列切成两段分别做稀疏 MLA，各自拿到
# out 与 LSE，再按 SGLang cp_lse_ag_out_rs 的公式合并，结果应与一次性
# 对整段做注意力一致。公式取自 sglang/srt/layers/dcp/comm.py：
#   global_lse = logsumexp(lse_per_rank, dim=0)
#   out = sum(out_i * exp(lse_i - global_lse))
# MLA 变体不切头，只有序列维被切开。
#
# flashinfer 的 run 支持 return_lse / return_lse_base_on_e：后者给出自然对数
# 的 LSE，与上式一致（默认的 2 为底 LSE 需要乘 ln2 换算）。


def build(heads, dim_ckv, dim_kpe, rows):
    torch.manual_seed(7)
    wrapper = flashinfer.BatchMLAPagedAttentionWrapper(
        torch.empty(64 * 1024 ** 2, device="cuda", dtype=torch.uint8))
    q_nope = torch.randn(rows, heads, dim_ckv, device="cuda", dtype=torch.bfloat16) * 0.1
    q_pe = torch.randn(rows, heads, dim_kpe, device="cuda", dtype=torch.bfloat16) * 0.1
    return wrapper, q_nope, q_pe


def attend(wrapper, q_nope, q_pe, ckv, kpe, indices, want_lse):
    # 每行 query 独立成 batch，与本仓 _sparse_mla 的批化方式一致。
    rows = q_nope.shape[0]
    indptr = torch.arange(0, rows + 1, device="cuda", dtype=torch.int32)
    wrapper.plan(qo_indptr=indptr, kv_indptr=indptr * indices.shape[1],
                 kv_indices=indices.reshape(-1), kv_len_arr=torch.full((rows,), indices.shape[1],
                                                                      device="cuda", dtype=torch.int32),
                 num_heads=q_nope.shape[1], head_dim_ckv=ckv.shape[1],
                 head_dim_kpe=kpe.shape[1], page_size=1, causal=False,
                 sm_scale=(ckv.shape[1] + kpe.shape[1]) ** -0.5,
                 q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    if want_lse:
        out, lse = wrapper.run(q_nope, q_pe, ckv.unsqueeze(1), kpe.unsqueeze(1),
                               return_lse=True, return_lse_base_on_e=True)
        return out, lse
    return wrapper.run(q_nope, q_pe, ckv.unsqueeze(1), kpe.unsqueeze(1)), None


def main():
    torch.cuda.init()
    heads, dim_ckv, dim_kpe = 8, 512, 64
    rows, total = 4, 256
    wrapper, q_nope, q_pe = build(heads, dim_ckv, dim_kpe, rows)
    ckv = torch.randn(total, dim_ckv, device="cuda", dtype=torch.bfloat16) * 0.1
    kpe = torch.randn(total, dim_kpe, device="cuda", dtype=torch.bfloat16) * 0.1

    full_indices = torch.arange(total, device="cuda", dtype=torch.int32).unsqueeze(0).expand(rows, -1).contiguous()
    whole, _ = attend(wrapper, q_nope, q_pe, ckv, kpe, full_indices, False)
    torch.cuda.synchronize()

    # 2 路 DCP：前半段与后半段各自计算，再按 LSE 合并。
    halves = [torch.arange(0, total // 2, device="cuda", dtype=torch.int32),
              torch.arange(total // 2, total, device="cuda", dtype=torch.int32)]
    parts = []
    for half in halves:
        indices = half.unsqueeze(0).expand(rows, -1).contiguous()
        out, lse = attend(wrapper, q_nope, q_pe, ckv, kpe, indices, True)
        parts.append((out.float(), lse.float()))
    torch.cuda.synchronize()

    merged = Glm53Model.merge_dcp(parts)

    diff = (merged.float() - whole.float()).abs()
    rel = diff.max().item() / whole.float().abs().max().item()
    print(f"整体计算最大值 {whole.float().abs().max().item():.4f}")
    print(f"DCP 合并最大绝对误差 {diff.max().item():.6f}，相对误差 {rel:.2e}")
    assert rel < 5e-2, f"DCP 两路合并与整体计算偏差过大: {rel:.2e}"
    print("DCP 两路 LSE 合并: OK")


if __name__ == "__main__":
    main()
