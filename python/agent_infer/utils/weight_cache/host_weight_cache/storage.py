import ctypes
import json
import mmap
import os
from pathlib import Path
import time
import uuid

from cuda.bindings import runtime
from safetensors import safe_open
import torch

from .protocol import slice_shape
from ..cuda_ipc import check


def align(value, boundary):
    return (value + boundary - 1) // boundary * boundary


class Storage:
    def __init__(self, checkpoint):
        self.path = Path(checkpoint).absolute()
        self.regions, self.tensors = [], {}
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.mlock.argtypes = self.libc.munlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        self.manifest = {"version": uuid.uuid4().hex, "checkpoint": str(self.path), "tensors": {}}

    def load(self):
        begin = time.perf_counter()
        if self.path.is_file():
            files = [self.path]
        else:
            index = self.path / "model.safetensors.index.json"
            names = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
            files = [self.path / name for name in names]
        for filename in files:
            self.add_file(filename)
            print(f"cached {len(self.regions)}/{len(files)} {filename.name}", flush=True)
        self.load_seconds = time.perf_counter() - begin
        self.tensor_bytes = sum(entry["nbytes"] for entry in self.manifest["tensors"].values())

    def add_file(self, filename):
        entries, offset = {}, 0
        with safe_open(filename, framework="pt", device="cpu") as source:
            for name in source.keys():
                tensor = source.get_tensor(name)
                offset = align(offset, 64)
                nbytes = tensor.numel() * tensor.element_size()
                entries[name] = {"region": len(self.regions), "offset": offset,
                    "shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch."),
                    "safetensors_dtype": source.get_slice(name).get_dtype(), "nbytes": nbytes}
                offset += nbytes
            size = align(offset, mmap.PAGESIZE)
            fd = os.memfd_create("host-weight-cache-" + filename.name, os.MFD_CLOEXEC)
            os.ftruncate(fd, size)
            mapping = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            base = torch.frombuffer(mapping, dtype=torch.uint8)
            for name, entry in entries.items():
                tensor = source.get_tensor(name)
                target = base.narrow(0, entry["offset"], entry["nbytes"]).view(tensor.dtype).view(tensor.shape)
                target.copy_(tensor)
                self.tensors[name] = target
            pointer = base.data_ptr()
            assert self.libc.mlock(pointer, size) == 0, ctypes.get_errno()
            self.regions.append((fd, mapping, pointer, size))
            assert not self.manifest["tensors"].keys() & entries.keys()
            self.manifest["tensors"].update(entries)

    def register(self):
        begin = time.perf_counter()
        # portable 注册供 daemon 内全部可见 GPU 的上传流复用；rank 不注册 CPU 页。
        for _, _, pointer, size in self.regions:
            check(runtime.cudaHostRegister(pointer, size, 1))
        self.register_seconds = time.perf_counter() - begin

    def read(self, name, axis, start, size):
        slice_shape(self.manifest["tensors"][name], axis, start, size)
        tensor = self.tensors[name]
        return tensor if axis is None else tensor.narrow(axis, start, size)

    def close(self):
        for _, _, pointer, _ in self.regions:
            check(runtime.cudaHostUnregister(pointer))
        self.tensors.clear()
        for fd, mapping, pointer, size in self.regions:
            assert self.libc.munlock(pointer, size) == 0, ctypes.get_errno()
            mapping.close()
            os.close(fd)
        self.regions.clear()
