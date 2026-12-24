"""Bounded capture of the isolated client.

Each request waits for its response, keeping at most one frame in flight. The
capture thread continues updating while the policy is busy. All timestamps are
Windows QPC.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np

from osu_vision.capture.reader import LatestFrame
from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.stats import percentiles
from osu_vision.transport.protocol import SOUND, Shot, no_sounds

NOTE = (
    "Windows QPC only for round trips. DXGI updates may include cursor "
    "updates; processed FPS is not game-render FPS. Excludes input and game "
    "judgement."
)


class Watched(Protocol):
    """The captured window; the guard runs before and after every frame."""

    def problem(self) -> str | None: ...


class Asker(Protocol):
    """Where frames go: the receiver."""

    def ask(self, shot: Shot) -> dict: ...


class Ears(Protocol):
    """Where sound comes from, if any."""

    def take(self) -> list[tuple[int, float]]: ...


@dataclass
class Measurements:
    source_interval_ms: list[float] = field(default_factory=list)
    capture_age_ms: list[float] = field(default_factory=list)
    preprocess_ms: list[float] = field(default_factory=list)
    request_response_ms: list[float] = field(default_factory=list)
    update_to_response_ms: list[float] = field(default_factory=list)
    identical_pixel_frames: int = 0
    sounds: int = 0
    last_reply: dict | None = None
    played: dict | None = None  # What the hands did, if there were any.
    last_frame: np.ndarray | None = None
    stop_reason: str = "duration"
    error: str | None = None
    elapsed_s: float = 0.0

    @property
    def frames(self) -> int:
        return len(self.request_response_ms)

    def as_dict(self) -> dict[str, Any]:
        late = np.array(self.update_to_response_ms) > 16.667
        return {
            "frames": self.frames,
            "elapsed_s": self.elapsed_s,
            "processed_fps": self.frames / max(self.elapsed_s, 1e-9),
            "identical_pixel_frames": self.identical_pixel_frames,
            "sounds": self.sounds,
            "source_interval_ms": percentiles(self.source_interval_ms),
            "capture_age_ms": percentiles(self.capture_age_ms),
            "preprocess_ms": percentiles(self.preprocess_ms),
            "request_response_ms": percentiles(self.request_response_ms),
            "dxgi_update_to_response_ms": percentiles(
                self.update_to_response_ms
            ),
            "response_over_16_67ms_fraction": float(late.mean())
            if len(late)
            else None,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "last_prediction": self.last_reply,
            "played": self.played,
            "note": NOTE,
        }


class Session:
    """Consume new frames until the time is up or the window changes."""

    def __init__(
        self, target: Watched, asker: Asker, ears: Ears | None = None
    ):
        self.target = target
        self.asker = asker
        self.ears = ears
        self.result = Measurements()
        self._stamp: float | None = None

    def run(self, reader: LatestFrame, seconds: float) -> None:
        start = time.perf_counter()
        try:
            while time.perf_counter() - start < seconds:
                # A nonblocking read enforces the duration on a static screen.
                problem = self.target.problem() or self._step(reader)
                if problem:
                    self.result.stop_reason = problem
                    break
        except Exception as error:  # noqa: BLE001 - reported in the result
            self.result.error = str(error) or type(error).__name__
            self.result.stop_reason = "error"
        self.result.elapsed_s = time.perf_counter() - start

    def _step(self, reader: LatestFrame) -> str | None:
        pair = reader.newer_than(self._stamp)
        if pair is None:
            time.sleep(0.0005)
            return None
        pixels, stamp = pair
        self._check_clock(stamp)
        started_ns = time.perf_counter_ns()
        frame = cv2.resize(
            pixels, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
        )
        # Pixels taken while the window changed may show another app.
        if self.target.problem():
            return "window_changed_during_capture"
        result = self.result
        if result.last_frame is not None:
            same = np.array_equal(frame, result.last_frame)
            result.identical_pixel_frames += same
        result.last_frame = frame
        ready_ns = time.perf_counter_ns()
        if ready_ns / 1e9 < stamp:
            raise RuntimeError(
                "DXGI timestamp is not in the expected Windows QPC domain"
            )
        self._ask(frame, stamp, started_ns, ready_ns)
        return None

    def _check_clock(self, stamp):
        if self._stamp is not None:
            if stamp <= self._stamp:
                raise RuntimeError("Capture timestamp regressed")
            interval = (stamp - self._stamp) * 1000
            self.result.source_interval_ms.append(interval)
        self._stamp = stamp

    def _ask(self, frame, stamp, started_ns, ready_ns):
        result, seq = self.result, self.result.frames
        sounds = self._sounds()
        result.sounds += len(sounds)
        shot = Shot(seq, int(stamp * 1e9), ready_ns, frame, sounds)
        reply = self.asker.ask(shot)
        done_ns = time.perf_counter_ns()
        result.last_reply = reply
        result.capture_age_ms.append((ready_ns / 1e9 - stamp) * 1000)
        result.preprocess_ms.append((ready_ns - started_ns) / 1e6)
        result.request_response_ms.append((done_ns - ready_ns) / 1e6)
        result.update_to_response_ms.append((done_ns / 1e9 - stamp) * 1000)

    def _sounds(self) -> np.ndarray:
        if self.ears is None:
            return no_sounds()
        return np.array(self.ears.take(), SOUND)
