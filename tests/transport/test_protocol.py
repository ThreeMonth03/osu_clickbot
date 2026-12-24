import socket
from threading import Thread

import numpy as np
import pytest

from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.transport.protocol import (
    HEADER,
    MAGIC,
    MAX_SOUNDS,
    SOUND,
    read_reply,
    read_shot,
    send_reply,
)


def test_fragmented_frame_with_sound_and_reply():
    a, b = socket.socketpair()
    sounds = np.array([(90, 0.5), (95, 0.0)], SOUND)
    packet = HEADER.pack(MAGIC, 17, 99, 101, 2, 2, 2)
    packet += sounds.tobytes() + bytes(range(12))

    def send():
        with a:
            for byte in packet:
                a.sendall(bytes([byte]))
            assert read_reply(a) == {"seq": 17}

    thread = Thread(target=send)
    thread.start()
    with b:
        shot = read_shot(b)
        assert (shot.seq, shot.captured_ns, shot.sent_ns) == (17, 99, 101)
        assert shot.frame.tolist() == np.arange(12).reshape(2, 2, 3).tolist()
        assert shot.sounds.tolist() == sounds.tolist()
        send_reply(b, {"seq": 17})
    thread.join(timeout=2)
    assert not thread.is_alive()


@pytest.mark.parametrize(
    "size",
    [(WIDTH + 1, HEIGHT, 0), (WIDTH, 0, 0), (WIDTH, HEIGHT, MAX_SOUNDS + 1)],
)
def test_reject_sizes_beyond_the_limits(size):
    a, b = socket.socketpair()
    with a, b:
        a.sendall(HEADER.pack(MAGIC, 0, 0, 0, *size))
        with pytest.raises(ValueError):
            read_shot(b)


def test_truncated_frame():
    a, b = socket.socketpair()
    a.sendall(b"OSV")
    a.close()
    with b, pytest.raises(EOFError):
        read_shot(b)
