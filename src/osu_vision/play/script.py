"""A schedule as the plain data of a reply. Windows and WSL share it."""

from __future__ import annotations

from osu_vision.control.command import Command, Schedule

FREE = -1  # Neither key is down.


def write_schedule(schedule: Schedule) -> dict:
    """Turn a schedule into the plain data of a reply."""
    commands = schedule.commands
    return {
        "from_ms": schedule.from_ms,
        "x": [round(c.x, 2) for c in commands],
        "y": [round(c.y, 2) for c in commands],
        "key": [c.key if c.pressed else FREE for c in commands],
    }


def read_schedule(reply: dict) -> Schedule:
    """Turn the data of a reply back into a schedule, or refuse it."""
    columns = reply["x"], reply["y"], reply["key"]
    commands = [
        Command(float(x), float(y), key != FREE, max(key, 0))
        for x, y, key in zip(*columns, strict=True)
    ]
    if any(command.key not in (0, 1) for command in commands):
        raise ValueError("Unknown key in the schedule")
    return Schedule(int(reply["from_ms"]), commands)
