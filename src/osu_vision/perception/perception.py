"""From pixels, and optionally sound, to targets with hit times."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.perception.detector import (
    Detection,
    ObjectDetector,
    decode,
)
from osu_vision.perception.history import FrameHistory
from osu_vision.perception.rhythm import Rhythm
from osu_vision.perception.tracker import HitTracker, Track, Tracking

# For the FL mod, which only the operator can announce.
FLASHLIGHT = Tracking(remember_after=4)

_BLANK = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
REFRESH_MS = 100.0  # How often the beat is read again.


@dataclass(frozen=True)
class Sight:
    """Everything one frame adds: targets by hit time, balls, a spinner."""

    tracks: list[Track]
    balls: list[Detection]
    spinning: bool
    radius: float = 18.0  # Of the notes, in frame pixels.


class Perception:
    """Pixels and capture timestamps in, targets with hit times out.

    Sound is optional: `listen` adds onset strengths on the same clock.
    """

    def __init__(
        self,
        model: ObjectDetector,
        rhythm: Rhythm | None = None,
        tracking: Tracking | None = None,
    ):
        self.model, self._tracking = model, tracking
        self.device = next(model.parameters()).device
        self._bias = model.approach_bias.cpu().numpy()
        self._rhythm_like = rhythm or Rhythm()
        self._last_ms: float | None = None
        self._forget()
        for _ in range(20):
            self._infer(self._history.add(0.0, _BLANK))
        self._forget()

    def _forget(self):
        self.tracker = HitTracker(self._tracking)
        self.rhythm = self._rhythm_like.fresh()
        self._judged: set[int] = set()
        self._refreshed_ms = -np.inf
        self._history = FrameHistory(self.model.shape.lags_ms)

    def _infer(self, pixels: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(pixels).to(self.device).permute(2, 0, 1)[None]
        with torch.inference_mode():
            return self.model(x.float() / 255)[0].cpu().numpy()

    def listen(self, times_ms, strengths) -> None:
        """Add onset strengths heard at these capture-clock times."""
        for time_ms, strength in zip(times_ms, strengths, strict=True):
            self.rhythm.beats.add(time_ms, strength)

    def look(self, frame: np.ndarray, now_ms: float) -> Sight:
        if self._last_ms is not None and not 0 < now_ms - self._last_ms < 1000:
            self._forget()
        self._last_ms = now_ms
        output = self._infer(self._history.add(now_ms, frame))
        heads, balls, spinning = decode(output, approach_bias=self._bias)
        tracks = self.tracker.update(now_ms, heads)
        self._use_rhythm(now_ms)
        tracks.sort(key=lambda t: t.due_ms)
        return Sight(tracks, balls, spinning, self.tracker.radius)

    def _use_rhythm(self, now_ms: float) -> None:
        for track in self.tracker.tracks:
            past = track.hit_ms is not None and track.hit_ms < now_ms
            if past and id(track) not in self._judged:
                self._judged.add(id(track))
                self.rhythm.judge(track)
        self._judged &= {id(track) for track in self.tracker.tracks}
        if now_ms - self._refreshed_ms > REFRESH_MS:
            self.rhythm.refresh()
            self._refreshed_ms = now_ms
        for track in self.tracker.tracks:
            if not track.done:
                track.nudge_ms = self.rhythm.nudge(track)
