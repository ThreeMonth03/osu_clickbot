"""The live policy of the observation-only mode: plans, never inputs."""

from __future__ import annotations

from pathlib import Path

import torch

from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.perception.detector import TASK
from osu_vision.perception.perception import Perception
from osu_vision.perception.ring_network import load_eyes
from osu_vision.transport.protocol import Shot

LATE_MS = 30.0  # A target this overdue is no longer worth planning.


class Planner:
    """Describe what each frame shows as plain data. It never acts."""

    task = TASK

    def __init__(
        self,
        detector: str | Path,
        rings: str | Path | None = None,
        device: str | None = None,
    ):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.perception = Perception(load_eyes(detector, rings, self.device))

    def predict(self, shot: Shot) -> dict:
        """Plan from one frame; positions are 0..1, times relative to it."""
        now = shot.captured_ns / 1e6
        sounds = shot.sounds
        self.perception.listen(sounds["at_ns"] / 1e6, sounds["strength"])
        sight = self.perception.look(shot.frame, now)
        plan = []
        for track in sight.tracks:
            if track.due_ms < now - LATE_MS:
                track.done_ms = now
                continue
            plan.append(
                {
                    "x": track.x / WIDTH,
                    "y": track.y / HEIGHT,
                    "hit_in_ms": track.due_ms - now,
                    "slider": track.is_slider,
                }
            )
        rate = self.perception.tracker.rate
        return {
            "prediction_kind": "object_plan_shadow",
            "plan": plan[:6],
            "slider_balls": [(b.x / WIDTH, b.y / HEIGHT) for b in sight.balls],
            "spinning": sight.spinning,
            "preempt_ms": 1 / rate if rate else None,
            "beat_trusted": self.perception.rhythm.trusted,
        }
