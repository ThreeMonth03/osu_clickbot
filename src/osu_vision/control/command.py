"""What the hands are told to do. Free of PyTorch, which Windows lacks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    """The cursor in frame pixels and the state of the keys at one moment."""

    x: float
    y: float
    pressed: bool
    key: int  # Alternates 0/1 so fast streams get distinct presses.


@dataclass(frozen=True)
class Schedule:
    """One command per millisecond of the capture clock."""

    from_ms: int
    commands: list[Command]
