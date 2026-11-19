import time
import weakref

from cuda.bindings import driver, runtime
import torch

from .ipc import DeviceBytes, weight_view
from ..cuda_ipc import check, open_handle
from ..weight_cache_rpc import request


class Lease:
    def __init__(self, address, deployment, rank):
        begin = time.perf_counter()
        self.address = address
        self.device = torch.cuda.current_device()
        uuid = str(torch.cuda.get_device_properties(self.device).uuid)
        reply = request(address, "attach", deployment=deployment, rank=rank, uuid=uuid)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        self.identity = reply["lease"]
        # rank 在首次分配 CUDA Tensor 前也可以附着，需要先建立当前 CUDA context。
        check(runtime.cudaSetDevice(self.device))
        self.mapping = open_handle(reply["handle"])
        buffer = DeviceBytes(self.mapping, reply["bytes"])
        self.buffer = weakref.ref(buffer)
        base = buffer.tensor()
        self.weights = {name: weight_view(base, entry) for name, entry in reply["weights"].items()}
        self.stats = {"attach_seconds": time.perf_counter() - begin, "mapped_bytes": reply["bytes"],
                      "cache_id": reply["cache_id"]}

    def close(self):
        self.weights.clear()
        assert self.buffer() is None, "先释放模型对 device cache 权重的引用"
        with torch.cuda.device(self.device):
            check(driver.cuIpcCloseMemHandle(self.mapping))
        reply = request(self.address, "release", lease=self.identity)
        assert reply == {"released": True}, reply
