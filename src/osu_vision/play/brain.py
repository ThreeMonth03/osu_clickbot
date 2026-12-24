"""The playing half in WSL: a frame in, a schedule of commands out."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from osu_vision.control.controller import Controller, Timing
from osu_vision.control.pilot import Pilot
from osu_vision.perception.detector import TASK, load_detector
from osu_vision.perception.perception import FLASHLIGHT, Perception
from osu_vision.play.script import write_schedule
from osu_vision.transport.protocol import Shot


@dataclass(frozen=True)
class Setup:
    """What the operator knows and the pixels do not tell."""

    flashlight: bool = False
    lead_ms: float = 0.0  # Press this early to make up for a fixed delay.


class Brain:
    """Answer each frame with what the hands should do next."""

    task = TASK

    def __init__(
        self,
        checkpoint: str | Path,
        setup: Setup | None = None,
        device: str | None = None,
    ):
        setup = setup or Setup()
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.perception = Perception(
            load_detector(checkpoint, self.device),
            tracking=FLASHLIGHT if setup.flashlight else None,
        )
        timing = Timing(lead_ms=setup.lead_ms)
        self.pilot = Pilot(Controller(timing, sweeps=setup.flashlight))

    def predict(self, shot: Shot) -> dict:
        now = shot.captured_ns / 1e6
        sounds = shot.sounds
        self.perception.listen(sounds["at_ns"] / 1e6, sounds["strength"])
        schedule = self.pilot.plan(
            now, lambda: self.perception.look(shot.frame, now)
        )
        return {"prediction_kind": "schedule", **write_schedule(schedule)}
