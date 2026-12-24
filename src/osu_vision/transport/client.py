"""The sending end: ask the receiver about one frame and check its answer."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from contextlib import contextmanager

from osu_vision.transport.protocol import (
    Shot,
    check_reply,
    read_reply,
    send_shot,
)


class RemotePolicy:
    """Send frames to a receiver over one connection."""

    def __init__(self, connection: socket.socket):
        self.connection = connection

    def ask(self, shot: Shot) -> dict:
        send_shot(self.connection, shot)
        return check_reply(read_reply(self.connection), shot.seq)


@contextmanager
def connect(host: str, port: int) -> Iterator[RemotePolicy]:
    with socket.create_connection((host, port), timeout=10) as connection:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.settimeout(5)
        yield RemotePolicy(connection)
