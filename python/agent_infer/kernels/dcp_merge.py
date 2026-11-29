"""DCP packed 输出的 logsumexp 归一化与顺序累加。

packed 行按 uint32 保存 V（dim 个 BF16 的 bit pattern）与 LSE（1 个 FP32 的 bit
pattern）。本 kernel 从 packed 尾部直接读 LSE，自己算 global LSE 与各 rank 权重，
再按 rank 顺序乘累加，只写当前 rank 自己的 head 切片。

这样每层不再产生 PyTorch 的 logsumexp/nan_to_num/exp/sub 一串小 kernel；数值上与
`torch.logsumexp(lses, dim=0)` 加 `nan_to_num(exp(lses - global_lse))` 的基线逐位
相同（见 tests/correctness/glm53_dcp_fused_merge_check.py）。
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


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
def _sub_rn(a, b):
    return tl.inline_asm_elementwise(
        "sub.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32,
        is_pure=True, pack=1)


@triton.jit
def _exp(a):
    # tl.exp 走近似指令（与 PyTorch kernel 逐位不同）；libdevice 才是 PyTorch 的 expf。
    return libdevice.exp(a)


@triton.jit
def _bf16_rn(a):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,r", [a], dtype=tl.bfloat16,
        is_pure=True, pack=1)


@triton.jit
def _lse(words, word_index):
    # packed 尾部的 LSE 按 int32 存放，取回 FP32 的 bit pattern。
    return tl.load(words + word_index).to(tl.float32, bitcast=True)


@triton.jit
def _merge_packed_v(out_ptr, packed_ptr, words_ptr, rows, heads, local_start,
                    local_heads, dim, ranks: tl.constexpr, block: tl.constexpr,
                    cast_bf16: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // local_heads
    head = local_start + pid % local_heads
    offsets = tl.arange(0, block)
    mask = offsets < dim
    # packed[..., :-1] 按 uint32 保存 V（dim=2 个 BF16）与 LSE（1 个 word）。
    # 直接按 BF16 指针读取时，每个 head 的 stride 是 dim+2，不复制 LSE。
    head_stride = dim + 2
    word_stride = dim // 2 + 1
    base = (row * heads + head) * head_stride
    word_base = (row * heads + head) * word_stride + word_stride - 1
    # 与 PyTorch logsumexp(dim=0) 一致：先把 -inf 的 max 视为 0，再求
    # sum(exp(lse - max))，最后 log(sum) + max。
    top = _lse(words_ptr, word_base)
    for rank in tl.static_range(1, ranks):
        top = tl.maximum(top, _lse(words_ptr, word_base + rank * rows * heads * word_stride))
    scale = tl.where(top == float("-inf"), 0.0, top)
    # PyTorch 的 sum(dim=0) 是 4 路分组累加（每组内按 rank 递增串行）再串行
    # 合并；按其它归约顺序会得到 1 ulp 的差别，因此这里照抄它的结构。
    acc0 = 0.0
    acc1 = 0.0
    acc2 = 0.0
    acc3 = 0.0
    for rank in tl.static_range(0, ranks):
        value = _exp(_sub_rn(
            _lse(words_ptr, word_base + rank * rows * heads * word_stride), scale))
        if rank % 4 == 0:
            acc0 = _add_rn(acc0, value)
        elif rank % 4 == 1:
            acc1 = _add_rn(acc1, value)
        elif rank % 4 == 2:
            acc2 = _add_rn(acc2, value)
        else:
            acc3 = _add_rn(acc3, value)
    total = _add_rn(_add_rn(_add_rn(acc0, acc1), acc2), acc3)
    global_lse = _add_rn(libdevice.log(total), scale)
    merged = tl.zeros((block,), tl.float32)
    for rank in tl.static_range(0, ranks):
        offset = word_base + rank * rows * heads * word_stride
        weight = _exp(_sub_rn(_lse(words_ptr, offset), global_lse))
        # nan_to_num：全 -inf 行会出现 -inf - -inf，权重必须归零而不是传播。
        weight = tl.where(weight != weight, 0.0, weight)
        values = tl.load(packed_ptr + base + rank * rows * heads * head_stride
                         + offsets, mask=mask, other=0.0)
        product = _mul_rn(values.to(tl.float32), weight)
        merged = product if rank == 0 else _add_rn(merged, product)
    out = pid * dim + offsets
    if cast_bf16:
        tl.store(out_ptr + out, _bf16_rn(merged), mask=mask)
    else:
        tl.store(out_ptr + out, merged, mask=mask)


def merge_packed_v(packed, rank, local_heads, cast_bf16=True):
    """从全 rank 的 packed 缓冲合并出当前 rank 的 out。

    packed 为 `[size, rows, heads, dim // 2 + 1]` 的 int32：前 `dim // 2` 个 word
    是该 head 的 BF16 V，最后一个 word 是该 rank 的 FP32 LSE。
    """
    size, rows, heads, words = packed.shape
    dim = (words - 1) * 2
    if dim <= 0 or local_heads <= 0:
        raise ValueError("DCP merge 的空 V/head")
    dtype = torch.bfloat16 if cast_bf16 else torch.float32
    out = torch.empty((rows, local_heads, dim), dtype=dtype, device=packed.device)
    _merge_packed_v[(rows * local_heads,)](
        out, packed.view(torch.bfloat16), packed, rows, heads, rank * local_heads,
        local_heads, dim, size, triton.next_power_of_2(dim), cast_bf16,
        num_warps=4)
    return out
