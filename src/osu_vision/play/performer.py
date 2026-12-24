"""Carry out schedules with a pair of hands, tick by tick.

Pure logic: the hands are given, so tests and the simulated exam use the same
code as real play. All times are the capture clock in milliseconds.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Protocol

from osu_vision.control.command import Command, Schedule
from osu_vision.frame import HEIGHT, WIDTH

# A longer pause than this is not made up for: the presses would come too late.
LONGEST_LAG_MS = 30


class Hands(Protocol):
    """Whatever moves the cursor and presses the two keys."""

    def move(self, x: float, y: float) -> None: ...

    def key(self, index: int, down: bool) -> None: ...


@dataclass(frozen=True)
class Stage:
    """Where the playfield lies on the desktop, in physical pixels."""

    region: tuple[int, int, int, int]

    def place(self, x: float, y: float) -> tuple[int, int]:
        """Turn frame pixels into a desktop pixel inside the playfield."""
        left, top, right, bottom = self.region
        across = left + (x + 0.5) * (right - left) / WIDTH - 0.5
        down = top + (y + 0.5) * (bottom - top) / HEIGHT - 0.5
        return (
            round(min(max(across, left), right - 1)),
            round(min(max(down, top), bottom - 1)),
        )


class Performer:
    """Follow the newest schedule that has begun."""

    def __init__(self, hands: Hands):
        self.hands = hands
        self.late_ms: list[float] = []  # Of every key press.
        self._waiting: deque[Schedule] = deque(maxlen=64)
        self._current: Schedule | None = None
        self._done_ms = -math.inf  # The last tick carried out.
        self._down: int | None = None

    def take(self, schedule: Schedule) -> None:
        """Queue a schedule; safe to call from another thread."""
        self._waiting.append(schedule)

    def act(self, now_ms: float) -> None:
        """Carry out every tick up to now, but move only once."""
        tick = math.floor(now_ms)
        first = int(max(self._done_ms + 1, tick - LONGEST_LAG_MS))
        latest: Command | None = None
        for at_ms in range(first, tick + 1):
            command = self._command(at_ms)
            if command is None:
                self.release()
                continue
            latest = command
            wanted = command.key if command.pressed else None
            if wanted != self._down:
                self.hands.move(command.x, command.y)
                self._switch(wanted)
                if wanted is not None:
                    self.late_ms.append(now_ms - at_ms)
        if latest is not None:
            self.hands.move(latest.x, latest.y)
        self._done_ms = max(self._done_ms, tick)

    def release(self) -> None:
        """Let go of the keys, whatever was planned."""
        self._switch(None)

    def _switch(self, wanted: int | None) -> None:
        if self._down is not None and self._down != wanted:
            self.hands.key(self._down, False)
        if wanted is not None and self._down != wanted:
            self.hands.key(wanted, True)
        self._down = wanted

    def _command(self, at_ms: int) -> Command | None:
        while self._waiting and self._waiting[0].from_ms <= at_ms:
            self._current = self._waiting.popleft()
        if self._current is None:
            return None
        index = at_ms - self._current.from_ms
        commands = self._current.commands
        return commands[index] if index < len(commands) else None
