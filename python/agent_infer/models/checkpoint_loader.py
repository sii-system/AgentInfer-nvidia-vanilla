from contextlib import ExitStack
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch


def open_checkpoint_loader(path):
    # 模型加载层选择后端，工具包只负责存储、IPC 和 GPU 上传。
    if address := os.environ.get("HOST_WEIGHT_CACHE_SOCKET"):
        from agent_infer.utils.weight_cache.host_weight_cache import CheckpointLoader as CacheCheckpointLoader

        return CacheCheckpointLoader(path, address=address)
    return CheckpointLoader(path)


class CheckpointLoader:
    # safetensors 文件按需打开，整个加载阶段复用句柄，并只读取本 rank 所需切片。
    def __init__(self, path):
        self.path = Path(path)
        self.stack = ExitStack()
        self.files = {}
        index = self.path / "model.safetensors.index.json"
        if index.exists():
            self.index = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.path / "model.safetensors", framework="pt", device="cpu") as file:
                self.index = dict.fromkeys(file.keys(), "model.safetensors")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def file(self, name):
        shard = self.index[name]
        if shard not in self.files:
            self.files[shard] = self.stack.enter_context(
                safe_open(self.path / shard, framework="pt", device="cpu"))
        return self.files[shard]

    def validate(self, shapes, dtypes=None):
        # get_slice 的形状和 dtype 检查只读 header，不把完整权重物化到 CPU。
        for name, shape in shapes.items():
            view = self.file(name).get_slice(name)
            assert tuple(view.get_shape()) == shape, f"权重形状不匹配: {name}"
            expected = dtypes[name] if dtypes is not None else "BF16"
            assert view.get_dtype() == expected, f"权重 dtype 不匹配: {name}: {view.get_dtype()} != {expected}"

    def read(self, name, axis=None, start=0, size=None):
        file = self.file(name)
        if axis is None:
            tensor = file.get_tensor(name)
        elif axis == 0:
            tensor = file.get_slice(name)[start:start + size]
        elif axis == 1:
            tensor = file.get_slice(name)[:, start:start + size]
        else:
            raise ValueError("权重切片仅支持行或列")
        return tensor

    def cuda(self, name, axis=None, start=0, size=None):
        return self.read(name, axis, start, size).to("cuda").contiguous()

    def copy(self, target, name, axis=None, start=0, size=None):
        source = self.read(name, axis, start, size)
        assert source.shape == target.shape, f"权重形状不匹配: {name}"
        assert source.dtype == target.dtype, f"权重 dtype 不匹配: {name}"
        target.copy_(source)
