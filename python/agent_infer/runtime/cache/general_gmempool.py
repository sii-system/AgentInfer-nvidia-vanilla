from math import lcm

import torch

from .pool import GmemPool
from .spec import align


class generalGmempool(GmemPool):
    shared = True

    def __init__(self, groups, num_blocks=None, *, memory_bytes=None):
        self.block_bytes = align(max(group.block_bytes for group in groups),
                                 lcm(*(group.alignment for group in groups)))
        if memory_bytes is not None:
            num_blocks = memory_bytes // self.block_bytes
            if num_blocks < 1:
                raise ValueError("KV 显存预算不足以分配一页")
        super().__init__(groups, (num_blocks,))

    def allocate(self):
        assert not self.storage
        raw = torch.empty(self.capacities[0] * self.block_bytes, device="cuda", dtype=torch.uint8)
        self.storage.append(raw)
        for group in self.groups:
            self.bind(group, raw, self.capacities[0], self.block_bytes)
