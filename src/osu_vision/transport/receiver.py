"""Serve one capture connection: frames in, observation-only replies out."""

from __future__ import annotations

import socket
import time
from typing import Protocol

from osu_vision.stats import percentiles
from osu_vision.transport.protocol import Shot, read_shot, send_reply
from osu_vision.transport.recording import Recorder


class Policy(Protocol):
    task: str
    device: str

    def predict(self, shot: Shot) -> dict: ...


class Echo:
    """No model: measures the transport alone."""

    task, device = "no_model", "echo"

    def predict(self, shot: Shot) -> dict:
        del shot
        return {}


class FrameOrder:
    """Both stamps come from the Windows clock and must move forward."""

    def __init__(self):
        self._seq = self._captured_ns = -1

    def check(self, shot: Shot) -> None:
        if (
            shot.seq <= self._seq
            or shot.captured_ns <= self._captured_ns
            or shot.sent_ns < shot.captured_ns
        ):
            raise ValueError("Non-monotonic frame metadata")
        self._seq, self._captured_ns = shot.seq, shot.captured_ns


class Receiver:
    def __init__(self, policy: Policy, recorder: Recorder | None = None):
        self.policy = policy
        self.recorder = recorder
        self.costs_ms: list[float] = []

    def listen(
        self, address: tuple[str, int], accept_timeout_s: float
    ) -> None:
        """Print READY, accept one connection and answer until it closes."""
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(address)
            listener.listen(1)
            listener.settimeout(accept_timeout_s)
            print("READY", flush=True)
            connection, _ = listener.accept()
        with connection:
            connection.settimeout(15)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._answer_all(connection)

    def _answer_all(self, connection):
        order = FrameOrder()
        while True:
            try:
                shot = read_shot(connection)
            except EOFError:
                return
            order.check(shot)
            start = time.perf_counter_ns()
            reply = {
                "seq": shot.seq,
                "action_applied": False,
                **self.policy.predict(shot),
            }
            self.costs_ms.append((time.perf_counter_ns() - start) / 1e6)
            send_reply(connection, reply)
            if self.recorder:
                self.recorder.add(shot, reply)
                if self.recorder.error:
                    raise RuntimeError(self.recorder.error)

    def report(self) -> dict:
        return {
            "frames": len(self.costs_ms),
            "mode": "shadow_no_inputs",
            "backend": self.policy.device,
            "inference_and_preprocess_ms": percentiles(self.costs_ms),
        }
