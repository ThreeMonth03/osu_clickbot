"""The playing half that thinks: a frame in, a schedule of commands out."""

from __future__ import annotations

from dataclasses import dataclass

from osu_vision.control.command import Schedule
from osu_vision.control.controller import Controller, Timing
from osu_vision.control.pilot import Outlook, Pilot
from osu_vision.perception.perception import FLASHLIGHT, Perception
from osu_vision.perception.reading import Network
from osu_vision.play.script import write_schedule
from osu_vision.transport.protocol import Shot


@dataclass(frozen=True)
class Setup:
    """What the operator knows and the pixels do not tell."""

    flashlight: bool = False
    lead_ms: float = 0.0  # Press this early to make up for a fixed delay.
    reaction_ms: float = Outlook.reaction_ms


class Brain:
    """Answer each frame with what the hands should do next."""

    task = "schedule"

    def __init__(
        self, network: Network, setup: Setup | None = None, device: str = ""
    ):
        setup, self.device = setup or Setup(), device
        self.perception = Perception(
            network, tracking=FLASHLIGHT if setup.flashlight else None
        )
        self.pilot = Pilot(
            Controller(Timing(lead_ms=setup.lead_ms), sweeps=setup.flashlight),
            Outlook(reaction_ms=setup.reaction_ms),
        )

    def think(self, shot: Shot) -> Schedule:
        now, sounds = shot.captured_ns / 1e6, shot.sounds
        self.perception.listen(sounds["at_ns"] / 1e6, sounds["strength"])
        return self.pilot.plan(
            now, lambda: self.perception.look(shot.frame, now)
        )

    def predict(self, shot: Shot) -> dict:
        """The same as the plain data of a reply."""
        return write_schedule(self.think(shot))
