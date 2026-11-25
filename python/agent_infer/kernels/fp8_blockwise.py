import torch

BLOCK = 128
FP8_MAX = 448.0
# 该 kernel 在编译期固化了 eps，传入其它值会在首个 group 上断言失败。
QUANT_EPS = 1e-10


def _deep_gemm():
    import torch.cuda as cuda

    # sgl_kernel 在导入期探测 GPU，必须先完成 CUDA 初始化。
    cuda.init()
    import deep_gemm
    import sgl_kernel

    return deep_gemm, sgl_kernel


def per_token_group_quant(x, group_size=BLOCK):
    # 每 token 沿 K 每 group_size 个元素一个 scale，得到 [M, K/group_size]。
    m, k = x.shape
    assert k % group_size == 0, f"K={k} 必须是 {group_size} 的整数倍"
    _, sgl_kernel = _deep_gemm()
    q = torch.empty(m, k, device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(m, k // group_size, device=x.device, dtype=torch.float32)
    sgl_kernel.sgl_per_token_group_quant_fp8(
        x.contiguous(), q, scale, group_size, QUANT_EPS, -FP8_MAX, FP8_MAX, False, False, None, None)
    return q, scale


def linear(x, weight, weight_scale):
    # x [M, K] 激活，weight [N, K] 块量化 fp8，weight_scale [N/128, K/128] fp32。
    deep_gemm, _ = _deep_gemm()
    assert weight.dtype == torch.float8_e4m3fn, f"权重必须是 fp8，实际 {weight.dtype}"
    q, scale = per_token_group_quant(x)
    out = torch.empty(x.shape[0], weight.shape[0], device=x.device, dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt((q, scale), (weight, weight_scale), out, recipe=(1, BLOCK, BLOCK))
    return out


def dequant(weight, weight_scale):
    # 块 scale 展开回逐元素，仅用于权重重排等无法走 GEMM 的场合。
    n, k = weight.shape
    rows, cols = -(-n // BLOCK), -(-k // BLOCK)
    assert tuple(weight_scale.shape) == (rows, cols), (
        f"块 scale 形状不匹配: {tuple(weight_scale.shape)} vs {(rows, cols)}")
    expanded = weight_scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:n, :k]
    return (weight.to(torch.float32) * expanded).to(torch.bfloat16)
