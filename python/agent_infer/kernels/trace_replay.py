import triton
import triton.language as tl


@triton.jit(do_not_specialize=["count"])
def _commit_trace(Rows, Slots, Sampled, LastSampled, count,
                  STRIDE: tl.constexpr, HEADER: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Slots + i, i < count, 0)
    row = Rows + slot * STRIDE
    # 行首保存游标，header 之后是固定 token 序列。
    cursor = tl.load(row, i < count, 0)
    traced = (i < count) & (cursor >= 0)
    token = tl.load(row + HEADER + cursor, traced, 0)
    ordinary = tl.load(Sampled + i, (i < count) & ~traced, 0)
    token = tl.where(traced, token, ordinary)
    tl.store(row, cursor + 1, traced)
    tl.store(Sampled + i, token, traced)
    tl.store(LastSampled + slot, token, i < count)


def commit_trace(rows, slots, sampled, last_sampled, *, header=1):
    count = slots.numel()
    _commit_trace[(triton.cdiv(count, 32),)](
        rows, slots, sampled, last_sampled, count, rows.stride(0), header, 32, num_warps=1)


def warm_trace(rows, tokens, *, header=1):
    # 零长度预热只加载 kernel，所有读写均被屏蔽。
    _commit_trace[(1,)](rows, tokens, tokens, tokens, 0, rows.stride(0), header, 32, num_warps=1)


@triton.jit
def _pack_verify(Slots, Last, Draft, Input, Rows, Staged, Lengths, Next,
                 WIDTH: tl.constexpr, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    request = tl.program_id(0)
    slot = tl.load(Slots + request)
    i = tl.arange(0, BLOCK)
    previous = tl.load(Last + slot)
    draft = tl.load(Draft + request * (WIDTH - 1) + i - 1, (i > 0) & (i < WIDTH), 0)
    if STRIDE:
        row = Rows + slot * STRIDE
        # Prefill 已消费首 token，游标 1 对应第一段投机提交。
        step = tl.load(row)
        offsets = row + tl.load(row + 1)
        begin = tl.load(offsets + step - 1)
        end = tl.load(offsets + step)
        length = end - begin
        tokens = row + 2 + begin
        committed = tl.load(tokens + i, i < length, -1)
        tl.store(Staged + request * WIDTH + i, committed, i < WIDTH)
        tl.store(Lengths + request, length)
        tl.store(Next + request, tl.load(tokens + length - 1))
        force = (i > 0) & (i < length)
        forced = tl.load(tokens + i - 1, force, 0)
        draft = tl.where(force, forced, draft)
        tl.store(row, step + 1)
    tl.store(Input + request * WIDTH + i, tl.where(i == 0, previous, draft), i < WIDTH)


def pack_verify_inputs(slots, last_sampled, draft_ids, input_ids, rows=None, staged=None, *, warmup=False):
    count, candidates = draft_ids.shape
    width = candidates + 1
    assert candidates > 0 and slots.shape == (count,) and input_ids.shape == (count, width)
    assert all(tensor.is_contiguous() for tensor in (slots, last_sampled, draft_ids, input_ids))
    if not count:
        return
    # Replay 将同一轮的输入和暂存结果写好，后端沿用验证后的提交顺序。
    tokens, lengths, next_tokens = staged if rows is not None else (None, None, None)
    if rows is not None:
        assert tokens.shape == input_ids.shape and lengths.shape == next_tokens.shape == (count,)
        assert all(tensor.is_contiguous() for tensor in staged)
    args = (slots, last_sampled, draft_ids, input_ids, rows, tokens, lengths, next_tokens,
            width, triton.next_power_of_2(width), rows.stride(0) if rows is not None else 0)
    if warmup:
        _pack_verify.warmup(*args, grid=(count,), num_warps=1)
    else:
        _pack_verify[(count,)](*args, num_warps=1)
