from multiprocessing.connection import Listener
import os
from pathlib import Path
import selectors
import socket
import struct
import time
import uuid

from cuda.bindings import driver
import torch

from .ipc import DeviceBytes, weight_view
from ..cuda_ipc import check, export_handle
from ..weight_cache_rpc import receive, send


@torch.no_grad()
def pack_weights(weights):
    entries, sources, size = {}, {}, 0
    for name, tensor in weights.items():
        assert tensor.is_cuda and tensor.device.index == torch.cuda.current_device(), name
        assert tensor.is_contiguous() and tensor.numel(), name
        shape = tuple(tensor.shape)
        identity = (tensor.data_ptr(), tensor.dtype, shape)
        if identity not in sources:
            size = (size + 255) // 256 * 256
            entry = (size, tensor.nbytes, str(tensor.dtype).removeprefix("torch."), shape)
            sources[identity] = (entry, tensor)
            size += tensor.nbytes
        entries[name] = sources[identity][0]
    assert size, "device cache 没有权重"
    # 每张卡使用独立的 IPC allocation，避免导出 Torch allocator 中的其他数据。
    alignment = 2 * 1024 ** 2
    capacity = (size + alignment - 1) // alignment * alignment
    pointer, = check(driver.cuMemAlloc(capacity))
    base = DeviceBytes(int(pointer), capacity).tensor()
    torch.cuda.synchronize()
    for entry, tensor in sources.values():
        weight_view(base, entry).copy_(tensor)
    torch.cuda.synchronize()
    return pointer, capacity, entries


class DeviceCache:
    def __init__(self, deployment, shards, load_weights):
        self.deployment = deployment
        self.cache_id = uuid.uuid4().hex
        self.leases = {}
        self.exits = selectors.DefaultSelector()
        self.shards = {}
        self.hits = 0
        begin = time.perf_counter()
        for device, rank in shards:
            with torch.cuda.device(device):
                device_uuid = str(torch.cuda.get_device_properties(device).uuid)
                assert device_uuid not in self.shards
                pointer, capacity, weights = pack_weights(load_weights(rank))
                torch.cuda.empty_cache()
                self.shards[device_uuid] = {
                    "device": device, "rank": rank, "pointer": pointer, "handle": export_handle(pointer),
                    "bytes": capacity, "weights": weights,
                }
        self.preload_seconds = time.perf_counter() - begin

    def release(self, lease):
        pid, fd = self.leases.pop(lease)
        self.exits.unregister(fd)
        os.close(fd)

    def handle(self, connection, command):
        for key, _ in self.exits.select(0):
            self.release(key.data)
        operation = command["operation"]
        if operation == "status":
            return {"pid": os.getpid(), "cache_id": self.cache_id, "active": len(self.leases),
                    "hits": self.hits, "preload_seconds": self.preload_seconds,
                    "shards": {device: {"rank": shard["rank"], "bytes": shard["bytes"]}
                               for device, shard in self.shards.items()}}
        if operation == "stop":
            if self.leases:
                return {"error": "仍有 rank 使用 device cache"}
            return {"stopped": True}
        with socket.fromfd(connection.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            credentials = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            pid, _, _ = struct.unpack("3i", credentials)
        if operation == "release":
            lease = command["lease"]
            if lease not in self.leases or self.leases[lease][0] != pid:
                return {"error": "device cache 租约不属于该进程"}
            self.release(lease)
            return {"released": True}
        assert operation == "attach"
        if command["deployment"] != self.deployment:
            return {"error": "device cache 的模型配置、布局版本或 TP 大小不匹配"}
        shard = self.shards.get(command["uuid"])
        if shard is None or shard["rank"] != command["rank"]:
            return {"error": "device cache 的 GPU UUID 或 TP 分片不匹配"}
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            return {"error": "rank 已退出"}
        lease = uuid.uuid4().hex
        self.leases[lease] = (pid, fd)
        # 用进程退出回收异常会话。控制连接结束时，IPC 映射可能仍在使用中。
        self.exits.register(fd, selectors.EVENT_READ, lease)
        self.hits += 1
        return {"lease": lease, "cache_id": self.cache_id,
                **{name: shard[name] for name in ("handle", "bytes", "weights")}}

    def close(self):
        self.exits.close()
        for shard in self.shards.values():
            with torch.cuda.device(shard["device"]):
                check(driver.cuMemFree(shard["pointer"]))


def serve(address, deployment, shards, load_weights):
    address = Path(address).absolute()
    address.parent.mkdir(parents=True, exist_ok=True)
    assert not address.exists() and len(os.fsencode(address)) <= 107, address
    cache = DeviceCache(deployment, shards, load_weights)
    os.umask(0o077)
    with Listener(str(address), family="AF_UNIX") as listener:
        print("device cache ready", flush=True)
        while True:
            with listener.accept() as connection:
                try:
                    command = receive(connection)
                except (EOFError, OSError):
                    continue
                reply = cache.handle(connection, command)
                try:
                    send(connection, reply)
                except OSError:
                    pass
                if reply.get("stopped"):
                    break
        cache.close()
