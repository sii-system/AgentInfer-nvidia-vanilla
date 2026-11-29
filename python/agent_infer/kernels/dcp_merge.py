"""DCP packed 输出的顺序 logsumexp 归一化合并。

LSE/weights 由 PyTorch 计算；本 kernel 只融合 V 的类型转换、逐 rank 乘法和
顺序累加，避免每个 transformer layer 再启动多次 elementwise kernel 并生成完整
[size, rows, heads, dim] FP32 partial 缓冲。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _mul_rn(a, b):
    # 不允许编译器把乘法折叠进 add 形成 FMA；PyTorch 基线是两个独立 kernel。
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32,
        is_pure=True, pack=1)


@triton.jit
def _add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32,
        is_pure=True, pack=1)


@triton.jit
def _bf16_rn(a):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,r", [a], dtype=tl.bfloat16,
        is_pure=True, pack=1)


@triton.jit
def _merge_packed_v(out_ptr, packed_ptr, weights_ptr, rows, heads, local_start,
                    local_heads, dim, ranks: tl.constexpr, block: tl.constexpr,
                    cast_bf16: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // local_heads
    local = pid % local_heads
    head = local_start + local
    offsets = tl.arange(0, block)
    mask = offsets < dim
    # packed[..., :-1] 按 uint32 保存 V（dim=2 个 BF16）与 LSE（1 个 word）。
    # 直接按 BF16 指针读取时，每个 head 的 stride 是 dim+2，不复制 LSE。
    head_stride = dim + 2
    base = (row * heads + head) * head_stride
    w = tl.load(weights_ptr + (row * heads + head))
    values = tl.load(packed_ptr + base + offsets, mask=mask, other=0.0)
    merged = _mul_rn(values.to(tl.float32), w.to(tl.float32))
    # 与 packed PyTorch 基线一致，按 rank 顺序执行乘法/累加，不做树形归约。
    for rank in range(1, ranks):
        offset = rank * rows * heads * head_stride + base
        w = tl.load(weights_ptr + rank * rows * heads + row * heads + head)
        values = tl.load(packed_ptr + offset + offsets, mask=mask, other=0.0)
        product = _mul_rn(values.to(tl.float32), w.to(tl.float32))
        merged = _add_rn(merged, product)
    out = pid * dim + offsets
    if cast_bf16:
        tl.store(out_ptr + out, _bf16_rn(merged), mask=mask)
    else:
        tl.store(out_ptr + out, merged, mask=mask)


def merge_packed_v(packed_v, weights, rank, local_heads, cast_bf16=True):
    """返回当前 rank 的 out；weights 已按 global LSE 归一化。"""
    size, rows, heads, dim = packed_v.shape
    if dim <= 0 or local_heads <= 0:
        raise ValueError("DCP merge 的空 V/head")
    dtype = torch.bfloat16 if cast_bf16 else torch.float32
    out = torch.empty((rows, local_heads, dim), dtype=dtype, device=packed_v.device)
    _merge_packed_v[(rows * local_heads,)](
        out, packed_v, weights, rows, heads, rank * local_heads,
        local_heads, dim, size, triton.next_power_of_2(dim), cast_bf16, num_warps=4)
    return out
