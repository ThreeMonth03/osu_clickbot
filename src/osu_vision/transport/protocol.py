"""Bounded, length-prefixed binary messages; JSON replies, no pickle."""

from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass, field

import numpy as np

from osu_vision.frame import HEIGHT, WIDTH

MAGIC = b"OSV2"
HEADER = struct.Struct("!4sIQQHHH")
MAX_REPLY = 16384
# Onset strengths heard since the last frame, by the clock of the frames.
SOUND = np.dtype([("at_ns", "<i8"), ("strength", "<f4")])
MAX_SOUNDS = 1024  # Five seconds.


def no_sounds() -> np.ndarray:
    return np.empty(0, SOUND)


@dataclass(frozen=True)
class Shot:
    """One captured frame with the sound that led up to it."""

    seq: int
    captured_ns: int
    sent_ns: int
    frame: np.ndarray
    sounds: np.ndarray = field(default_factory=no_sounds)


def exact(sock: socket.socket, size: int) -> bytes:
    buffer = bytearray()
    while len(buffer) < size:
        part = sock.recv(size - len(buffer))
        if not part:
            raise EOFError("Connection closed mid-message")
        buffer.extend(part)
    return bytes(buffer)


def send_shot(sock: socket.socket, shot: Shot) -> None:
    height, width = shot.frame.shape[:2]
    sounds = shot.sounds[-MAX_SOUNDS:]
    header = HEADER.pack(
        MAGIC,
        shot.seq,
        shot.captured_ns,
        shot.sent_ns,
        width,
        height,
        len(sounds),
    )
    sock.sendall(header + sounds.tobytes() + shot.frame.tobytes())


def read_shot(sock: socket.socket) -> Shot:
    magic, seq, captured, sent, width, height, count = HEADER.unpack(
        exact(sock, HEADER.size)
    )
    fits = 1 <= width <= WIDTH and 1 <= height <= HEIGHT
    if magic != MAGIC or not fits or count > MAX_SOUNDS:
        raise ValueError("Invalid frame header")
    sounds = np.frombuffer(exact(sock, count * SOUND.itemsize), SOUND)
    if not np.isfinite(sounds["strength"]).all():
        raise ValueError("Invalid sound")
    pixels = np.frombuffer(exact(sock, width * height * 3), np.uint8)
    frame = pixels.reshape(height, width, 3)
    return Shot(seq, captured, sent, frame, sounds)


def send_reply(sock: socket.socket, value: dict) -> None:
    data = json.dumps(value, allow_nan=False).encode()
    sock.sendall(struct.pack("!I", len(data)) + data)


def read_reply(sock: socket.socket) -> dict:
    (size,) = struct.unpack("!I", exact(sock, 4))
    if size > MAX_REPLY:
        raise ValueError("Reply exceeds limit")
    return json.loads(exact(sock, size))


def check_reply(reply: dict, seq: int) -> dict:
    """Refuse an answer to another frame, or one that acted on the game."""
    if reply.get("seq") != seq or reply.get("action_applied") is not False:
        raise RuntimeError("Frame/reply mismatch")
    return reply
