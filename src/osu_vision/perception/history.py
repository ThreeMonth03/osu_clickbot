"""Pick the older frames a detector with memory needs. One clock, in ms."""

from __future__ import annotations

from collections import deque

import numpy as np

KEEP_MS = 60.0  # Beyond the longest lag, for uneven capture.


class FrameHistory:
    def __init__(self, lags_ms: tuple[float, ...]):
        self.lags_ms = lags_ms
        self._frames: deque[tuple[float, np.ndarray]] = deque()

    def add(self, now_ms: float, frame: np.ndarray) -> np.ndarray:
        """Return the newest frame and its past, joined on the channels."""
        self._frames.append((now_ms, frame))
        oldest = now_ms - max(self.lags_ms) - KEEP_MS
        while self._frames[0][0] < oldest:
            self._frames.popleft()
        return np.concatenate([self._at(now_ms - g) for g in self.lags_ms], 2)

    def _at(self, wanted_ms: float) -> np.ndarray:
        nearest = min(self._frames, key=lambda f: abs(f[0] - wanted_ms))
        return nearest[1]


def stack_history(frames, times, lags_ms) -> np.ndarray:
    """Add its past to every frame of a finished recording."""
    history = FrameHistory(lags_ms)
    return np.stack(
        [history.add(now, f) for now, f in zip(times, frames, strict=True)]
    )
