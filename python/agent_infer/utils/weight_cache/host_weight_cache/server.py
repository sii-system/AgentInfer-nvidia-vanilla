from multiprocessing.connection import Listener
import os
from pathlib import Path
import threading
import time
import traceback

from cuda.bindings import driver, runtime
import torch

from .protocol import VERSION, span_bytes
from .storage import Storage
from ..cuda_ipc import check, open_handle
from ..weight_cache_rpc import receive, send


class Daemon:
    def __init__(self, checkpoint):
        torch.set_num_threads(2)
        begin = time.perf_counter()
        self.devices = {}
        for device in range(torch.cuda.device_count()):
            torch.cuda.set_device(device)
            torch.zeros(1, device="cuda").add_(1)
            torch.cuda.synchronize()
            self.devices[str(torch.cuda.get_device_properties(device).uuid)] = device
        assert self.devices, "daemon 需要至少一张可见 GPU"
        torch.cuda.set_device(0)
        self.storage = Storage(checkpoint)
        self.storage.load()
        self.storage.register()
        self.initialization = {"pid": os.getpid(), "checkpoint": self.storage.manifest["checkpoint"],
            "version": self.storage.manifest["version"], "devices": self.devices,
            "initialization_seconds": time.perf_counter() - begin,
            "load_seconds": self.storage.load_seconds, "register_seconds": self.storage.register_seconds,
            "tensor_bytes": self.storage.tensor_bytes,
            "registered_bytes": sum(region[3] for region in self.storage.regions)}
        self.lock = threading.Lock()
        self.active = self.completed = self.copies = self.payload = 0

    def status(self):
        with self.lock:
            return self.initialization | {"active": self.active, "completed": self.completed,
                                          "copies": self.copies, "bytes": self.payload}

    def session(self, connection, command):
        assert command["protocol"] == VERSION
        assert command["checkpoint"] == self.storage.manifest["checkpoint"]
        # rank 与 daemon 的逻辑 GPU 编号可不同，物理设备归属按 UUID 确认。
        device = self.devices[command["uuid"]]
        torch.cuda.set_device(device)
        stream = torch.cuda.Stream(device=device)
        ready = torch.cuda.Event.from_ipc_handle(device, command["ready"])
        done = torch.cuda.Event(interprocess=True)
        done.record(stream)
        allocations = {}
        copies = payload = 0
        with connection:
            send(connection, {"protocol": VERSION, "manifest": self.storage.manifest,
                              "server": self.initialization, "done": done.ipc_handle()})
            while True:
                command = receive(connection)
                if command["operation"] == "close":
                    stream.synchronize()
                    for pointer, _ in allocations.values():
                        check(driver.cuIpcCloseMemHandle(pointer))
                    with self.lock:
                        self.active -= 1
                        self.completed += 1
                        self.copies += copies
                        self.payload += payload
                    send(connection, {"copies": copies, "bytes": payload})
                    return
                assert command["operation"] == "copy" and command["sequence"] == copies
                begin = time.perf_counter()
                identity = command["allocation"]
                if command["handle"] is not None:
                    assert identity not in allocations
                    allocations[identity] = open_handle(command["handle"]), command["allocation_bytes"]
                pointer, capacity = allocations[identity]
                source = self.storage.read(command["name"], command["axis"], command["start"], command["size"])
                assert list(source.shape) == command["shape"]
                item = source.element_size()
                assert 0 <= command["offset"] and command["offset"] + span_bytes(
                    source.shape, command["stride"], item) <= capacity
                target = pointer + command["offset"]
                if command["ready"]:
                    ready.wait(stream)
                if source.is_contiguous() and command["stride"] == list(source.stride()):
                    check(runtime.cudaMemcpyAsync(target, source.data_ptr(), source.numel() * item,
                        runtime.cudaMemcpyKind.cudaMemcpyHostToDevice, stream.cuda_stream))
                else:
                    assert source.ndim == 2 and source.stride(1) == command["stride"][1] == 1
                    check(runtime.cudaMemcpy2DAsync(target, command["stride"][0] * item,
                        source.data_ptr(), source.stride(0) * item, source.shape[1] * item,
                        source.shape[0], runtime.cudaMemcpyKind.cudaMemcpyHostToDevice, stream.cuda_stream))
                done.record(stream)
                send(connection, {"sequence": copies, "queue_seconds": time.perf_counter() - begin})
                copies += 1
                payload += source.numel() * item


def thread_failure(args):
    traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback)
    os._exit(1)


def serve(checkpoint, address):
    address = Path(address).absolute()
    address.parent.mkdir(parents=True, exist_ok=True)
    assert not address.exists() and len(os.fsencode(address)) <= 107, address
    threading.excepthook = thread_failure
    daemon = Daemon(checkpoint)
    os.umask(0o077)
    threads = []
    try:
        with Listener(str(address), family="AF_UNIX") as listener:
            print("ready", daemon.status(), flush=True)
            while True:
                connection = listener.accept()
                command = receive(connection)
                if command["operation"] == "open":
                    with daemon.lock:
                        daemon.active += 1
                    thread = threading.Thread(target=daemon.session, args=(connection, command))
                    thread.start()
                    threads.append(thread)
                else:
                    assert command["operation"] in ("status", "stop")
                    status = daemon.status()
                    if command["operation"] == "stop":
                        assert status["active"] == 0, "先关闭全部加载会话"
                    send(connection, status)
                    connection.close()
                    if command["operation"] == "stop":
                        break
        for thread in threads:
            thread.join()
    finally:
        daemon.storage.close()
