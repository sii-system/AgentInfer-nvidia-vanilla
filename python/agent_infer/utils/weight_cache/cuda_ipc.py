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
