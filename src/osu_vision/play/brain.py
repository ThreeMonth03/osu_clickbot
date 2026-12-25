"""The playing half that thinks: a frame in, a schedule of commands out."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from osu_vision.control.command import Schedule
from osu_vision.control.controller import Controller, Timing
from osu_vision.control.pilot import Pilot
from osu_vision.perception.perception import FLASHLIGHT, Eyes, Perception
from osu_vision.play.script import write_schedule
from osu_vision.transport.protocol import Shot

# For handing the answer over, on top of the time it took to think.
SPARE_MS = 3.0


@dataclass(frozen=True)
class Setup:
    """What the operator knows and the pixels do not tell."""

    flashlight: bool = False
    lead_ms: float = 0.0  # Press this early to make up for a fixed delay.


class Pace:
    """How long thinking takes on this computer, learnt while playing.

    A plan that begins before it arrives disagrees with what the hands did
    meanwhile, so nearly every plan should arrive in time.
    """

    def __init__(self, guess_ms: float = 20.0):
        self._took_ms = deque([guess_ms], maxlen=90)

    def add(self, took_ms: float) -> None:
        self._took_ms.append(took_ms)

    @property
    def allowance_ms(self) -> float:
        return float(np.percentile(self._took_ms, 95)) + SPARE_MS


class Brain:
    """Answer each frame with what the hands should do next."""

    task = "schedule"

    def __init__(
        self, eyes: Eyes, setup: Setup | None = None, device: str = ""
    ):
        setup, self.device = setup or Setup(), device
        self.perception = Perception(
            eyes, tracking=FLASHLIGHT if setup.flashlight else None
        )
        self.pilot = Pilot(
            Controller(Timing(lead_ms=setup.lead_ms), sweeps=setup.flashlight)
        )
        self.pace = Pace()

    def think(self, shot: Shot) -> Schedule:
        started_ns = time.perf_counter_ns()
        now, sounds = shot.captured_ns / 1e6, shot.sounds
        self.perception.listen(sounds["at_ns"] / 1e6, sounds["strength"])
        # Both durations are of one clock each; the clocks never meet.
        waited_ms = (shot.sent_ns - shot.captured_ns) / 1e6
        schedule = self.pilot.plan(
            now,
            lambda: self.perception.look(shot.frame, now),
            waited_ms + self.pace.allowance_ms,
        )
        self.pace.add((time.perf_counter_ns() - started_ns) / 1e6)
        return schedule

    def predict(self, shot: Shot) -> dict:
        """The same as the plain data of a reply."""
        return write_schedule(self.think(shot))
