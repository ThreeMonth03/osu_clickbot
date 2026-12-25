"""Plan ahead of time, so that no command waits for the next frame.

A frame takes a while to arrive here and its answer takes a while to get back.
So every frame yields a schedule that starts a little later than the frame and
reaches well past the next one. A newer schedule replaces an older one from
its first command on. All times are the capture clock in milliseconds.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from osu_vision.control.command import Schedule
from osu_vision.control.controller import Controller
from osu_vision.perception.perception import Sight


@dataclass(frozen=True)
class Outlook:
    length_ms: int = 60  # Longer than nearly every gap between frames.


class Pilot:
    """Drives a controller whose commands are carried out somewhere else."""

    def __init__(self, controller: Controller, outlook: Outlook | None = None):
        self.controller = controller
        self.outlook = outlook or Outlook()
        self._next_ms: int | None = None  # The first tick still open.
        self._sent_until_ms = 0

    def plan(
        self, now_ms: float, look: Callable[[], Sight], reaction_ms: float
    ) -> Schedule:
        """Take in the frame captured at `now_ms` and plan from there.

        The schedule begins `reaction_ms` later and should arrive by then.
        Until it does, the hands go on with the one before. `look` runs after
        the presses that earlier schedules already made, so that it knows
        about them.
        """
        begin = math.ceil(now_ms + reaction_ms)
        if self._next_ms is not None:  # What was carried out stays so.
            begin = max(begin, self._next_ms)
        self._catch_up(begin)
        self.controller.observe(now_ms, look())
        ahead = range(begin, begin + self.outlook.length_ms)
        rehearsal = self.controller.rehearsal()
        commands = [rehearsal.command(float(tick)) for tick in ahead]
        self._next_ms, self._sent_until_ms = begin, ahead.stop
        return Schedule(begin, commands)

    def _catch_up(self, begin: int) -> None:
        """Repeat what was carried out since the last plan, for good."""
        if self._next_ms is None:
            return
        for tick in range(self._next_ms, min(begin, self._sent_until_ms)):
            self.controller.command(float(tick))
        if begin > self._sent_until_ms:  # Nothing was planned that far.
            self.controller.rest_until(float(begin))
