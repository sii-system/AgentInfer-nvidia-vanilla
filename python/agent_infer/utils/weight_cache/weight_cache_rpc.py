from multiprocessing.connection import Client

import msgpack


def send(connection, value):
    connection.send_bytes(msgpack.packb(value, use_bin_type=True))


def receive(connection):
    return msgpack.unpackb(connection.recv_bytes(), raw=False)


def request(address, operation, **fields):
    with Client(str(address), family="AF_UNIX") as connection:
        send(connection, {"operation": operation, **fields})
        return receive(connection)
