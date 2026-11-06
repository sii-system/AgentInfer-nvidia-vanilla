import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_metadata(Payload, Targets, BLOCK: tl.constexpr):
    item, tile = tl.program_id(0), tl.program_id(1)
    offset = tile * BLOCK + tl.arange(0, BLOCK)
    for i in tl.static_range(len(Targets)):
        if item == i:
            begin, count = tl.load(Payload + 2 * i), tl.load(Payload + 2 * i + 1)
            value = tl.load(Payload + begin + offset, offset < count, 0)
            tl.store(Targets[i] + offset, value, offset < count)


def warm_metadata(targets):
    # 只预热更新 kernel；长度为零，不改写图捕获前已经准备好的内容。
    header = torch.zeros(len(targets) * 2, device="cuda", dtype=torch.int64)
    _scatter_metadata[(len(targets), 1)](header, targets, 256)


def upload_metadata(values, targets):
    # 整数统一以 int64 传输，散写时转换到各固定目标的实际 dtype。
    assert len(values) == len(targets)
    header, flat = [], []
    start = 2 * len(values)
    for items, target in zip(values, targets, strict=True):
        assert len(items) <= target.numel()
        header.extend((start + len(flat), len(items)))
        flat.extend(items)
    host = torch.tensor(header + flat, dtype=torch.int64, pin_memory=True)
    payload = host.to("cuda", non_blocking=True)
    _scatter_metadata[(len(targets), triton.cdiv(max(map(len, values)), 256))](payload, targets, 256)
    return host, payload
