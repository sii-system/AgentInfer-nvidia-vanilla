from multiprocessing.connection import Client

import msgpack


VERSION = 1


def send(connection, value):
    connection.send_bytes(msgpack.packb(value, use_bin_type=True))


def receive(connection):
    return msgpack.unpackb(connection.recv_bytes(), raw=False)


def request(address, operation):
    with Client(str(address), family="AF_UNIX") as connection:
        send(connection, {"operation": operation})
        return receive(connection)


def slice_shape(entry, axis, start, size):
    shape = list(entry["shape"])
    if axis is None:
        assert start == 0 and size is None
    else:
        assert axis in (0, 1) and axis < len(shape)
        assert size is not None and size > 0 and 0 <= start <= shape[axis] - size
        shape[axis] = size
    return shape


def span_bytes(shape, stride, itemsize):
    assert len(shape) == len(stride) and all(n > 0 for n in shape) and all(s > 0 for s in stride)
    return (1 + sum((n - 1) * step for n, step in zip(shape, stride))) * itemsize
