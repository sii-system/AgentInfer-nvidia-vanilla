from multiprocessing.connection import Client
import os
from pathlib import Path
import time

import torch

from .ipc import Allocations
from .protocol import VERSION, slice_shape, span_bytes
from ..weight_cache_rpc import receive, send


class CheckpointLoader:
    def __init__(self, path, address=None):
        begin = time.perf_counter()
        self.device = torch.cuda.current_device()
        self.ready = torch.cuda.Event(interprocess=True)
        self.ready.record()
        self.connection = Client(str(address or os.environ["HOST_WEIGHT_CACHE_SOCKET"]), family="AF_UNIX")
        send(self.connection, {"operation": "open", "protocol": VERSION,
            "checkpoint": str(Path(path).absolute()),
            "uuid": str(torch.cuda.get_device_properties(self.device).uuid),
            "ready": self.ready.ipc_handle()})
        reply = receive(self.connection)
        assert reply["protocol"] == VERSION
        self.manifest, self.server = reply["manifest"], reply["server"]
        self.done = torch.cuda.Event.from_ipc_handle(self.device, reply["done"])
        self.allocations = Allocations()
        self.allocate_stream = torch.cuda.Stream(device=self.device)
        self.streams = {}
        self.stats = {"copies": 0, "bytes": 0, "rpc_seconds": 0.0, "server_queue_seconds": 0.0,
                      "attach_seconds": time.perf_counter() - begin}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def validate(self, shapes, dtypes=None):
        for name, shape in shapes.items():
            entry = self.manifest["tensors"][name]
            assert tuple(entry["shape"]) == tuple(shape), name
            assert entry["safetensors_dtype"] == (dtypes[name] if dtypes else "BF16"), name

    def cuda(self, name, axis=None, start=0, size=None):
        entry = self.manifest["tensors"][name]
        # 独立 allocator stream 配合 record_stream，避免每个新 Tensor 都 record ready。
        with torch.cuda.stream(self.allocate_stream):
            target = torch.empty(slice_shape(entry, axis, start, size),
                                 dtype=getattr(torch, entry["dtype"]), device=self.device)
        return self._copy(target, name, axis, start, size, fresh=True)

    def copy(self, target, name, axis=None, start=0, size=None):
        return self._copy(target, name, axis, start, size, fresh=False)

    def _copy(self, target, name, axis, start, size, fresh):
        entry = self.manifest["tensors"][name]
        assert target.is_cuda and target.device.index == self.device
        assert list(target.shape) == slice_shape(entry, axis, start, size)
        assert str(target.dtype).removeprefix("torch.") == entry["dtype"]
        assert target.is_contiguous() or (target.ndim == 2 and target.stride(1) == 1)
        allocation, offset, handle = self.allocations.locate(target)
        assert offset + span_bytes(target.shape, target.stride(), target.element_size()) <= allocation["bytes"]
        stream = torch.cuda.current_stream(target.device)
        self.streams[stream.cuda_stream] = stream
        if fresh:
            target.record_stream(stream)
        else:
            # 覆盖调用方已有 Tensor 前，上传流必须等待其此前的 GPU 使用。
            self.ready.record(stream)
        begin = time.perf_counter()
        send(self.connection, {"operation": "copy", "sequence": self.stats["copies"],
            "allocation": allocation["id"], "allocation_bytes": allocation["bytes"], "handle": handle,
            "offset": offset, "shape": list(target.shape), "stride": list(target.stride()),
            "name": name, "axis": axis, "start": start, "size": size, "ready": not fresh})
        reply = receive(self.connection)
        assert reply["sequence"] == self.stats["copies"]
        # ACK 表示上传和 done 已入队；GPU 消费等待 done，CPU 无需逐 Tensor 同步。
        self.done.wait(stream)
        self.stats["rpc_seconds"] += time.perf_counter() - begin
        self.stats["server_queue_seconds"] += reply["queue_seconds"]
        self.stats["copies"] += 1
        self.stats["bytes"] += target.numel() * target.element_size()
        return target

    def close(self):
        if self.connection is None:
            return
        begin = time.perf_counter()
        for stream in self.streams.values():
            stream.synchronize()
        send(self.connection, {"operation": "close"})
        completion = receive(self.connection)
        assert completion["copies"] == self.stats["copies"] and completion["bytes"] == self.stats["bytes"]
        self.connection.close()
        self.connection = None
        self.stats["allocations"] = len(self.allocations.entries)
        # daemon 已关闭 IPC 映射，此时才能释放客户端 allocation 保活引用。
        self.allocations.clear()
        self.streams.clear()
        self.stats["close_seconds"] = time.perf_counter() - begin
