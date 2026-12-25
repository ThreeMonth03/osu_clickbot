"""What the hands are told to do. Free of PyTorch, which Windows lacks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    """The cursor in frame pixels and the state of the keys at one moment.

    Presses are numbered, so that two plans can mean the same one even when
    they do not agree on its time.
    """

    x: float
    y: float
    pressed: bool
    press: int  # The number of the latest press, whether held or let go.

    @property
    def key(self) -> int:
        """Alternates 0/1 so fast streams get distinct presses."""
        return self.press % 2


@dataclass(frozen=True)
class Schedule:
    """One command per millisecond of the capture clock."""

    from_ms: int
    commands: list[Command]
