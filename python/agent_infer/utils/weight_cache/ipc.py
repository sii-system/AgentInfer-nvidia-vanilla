from bisect import bisect_right, insort
import ctypes

from cuda.bindings import driver


def check(result):
    assert int(result[0]) == 0, result
    return result[1:]


def export_handle(pointer):
    handle, = check(driver.cuIpcGetMemHandle(pointer))
    return ctypes.string_at(handle.getPtr(), 64)


def open_handle(data):
    assert len(data) == 64
    handle = driver.CUipcMemHandle()
    ctypes.memmove(handle.getPtr(), data, 64)
    pointer, = check(driver.cuIpcOpenMemHandle(handle, 1))
    return int(pointer)


class Allocations:
    def __init__(self):
        self.starts, self.entries, self.owners = [], {}, {}

    def locate(self, tensor):
        pointer = tensor.data_ptr()
        index = bisect_right(self.starts, pointer) - 1
        if index >= 0:
            base = self.starts[index]
            entry = self.entries[base]
            if pointer < base + entry["bytes"]:
                return entry, pointer - base, None
        base, size = check(driver.cuMemGetAddressRange(pointer))
        base, size = int(base), int(size)
        assert base not in self.entries
        entry = {"id": len(self.entries), "bytes": size}
        insort(self.starts, base)
        self.entries[base] = entry
        # IPC 映射存活期间保留底层 allocation，不按临时 Tensor 数量保活。
        self.owners[base] = tensor.untyped_storage()
        return entry, pointer - base, export_handle(base)

    def clear(self):
        self.owners.clear()
        self.entries.clear()
        self.starts.clear()
