import triton
import triton.language as tl


@triton.jit(do_not_specialize=["count"])
def _commit_trace(Rows, Slots, Sampled, LastSampled, count,
                  STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Slots + i, i < count, 0)
    row = Rows + slot * STRIDE
    # 行首保存下一次采样的偏移，随后是固定 token 序列。
    cursor = tl.load(row, i < count, 0)
    token = tl.load(row + 1 + cursor, i < count, 0)
    tl.store(row, cursor + 1, i < count)
    tl.store(Sampled + i, token, i < count)
    tl.store(LastSampled + slot, token, i < count)


def commit_trace(rows, slots, sampled, last_sampled):
    count = slots.numel()
    _commit_trace[(triton.cdiv(count, 32),)](
        rows, slots, sampled, last_sampled, count, rows.stride(0), 32, num_warps=1)


def warm_trace(rows, tokens):
    # 零长度预热只加载 kernel，所有读写均被屏蔽。
    _commit_trace[(1,)](rows, tokens, tokens, tokens, 0, rows.stride(0), 32, num_warps=1)
