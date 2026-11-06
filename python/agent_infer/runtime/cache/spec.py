from dataclasses import dataclass
from math import lcm, prod

import torch


def align(size, alignment):
    return (size + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class CacheTensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    alignment: int = 256

    @property
    def nbytes(self):
        return prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True)
class CacheGroupSpec:
    id: int
    name: str
    block_tokens: int
    tensors: tuple[CacheTensorSpec, ...]
    policy: str = "full"
    window: int = 0

    def __post_init__(self):
        assert self.block_tokens > 0 and self.tensors
        assert self.policy in ("full", "window", "state")
        assert self.policy != "window" or self.window > 0
        assert len({tensor.name for tensor in self.tensors}) == len(self.tensors)
        assert all(tensor.nbytes > 0 and tensor.alignment > 0 for tensor in self.tensors)

    @property
    def alignment(self):
        return lcm(*(lcm(tensor.alignment, tensor.dtype.itemsize) for tensor in self.tensors))

    @property
    def placements(self):
        offset, result = 0, []
        for tensor in self.tensors:
            offset = align(offset, lcm(tensor.alignment, tensor.dtype.itemsize))
            result.append((tensor, offset))
            offset += tensor.nbytes
        return result

    @property
    def block_bytes(self):
        tensor, offset = self.placements[-1]
        return align(offset + tensor.nbytes, self.alignment)

    def cpu_policy(self):
        from agent_infer._scheduler import FullCacheGroup, WindowCacheGroup, StateCacheGroup

        if self.policy == "full":
            return FullCacheGroup(self.id, self.block_tokens)
        if self.policy == "window":
            return WindowCacheGroup(self.id, self.block_tokens, self.window)
        assert self.block_tokens == 1
        return StateCacheGroup(self.id)
