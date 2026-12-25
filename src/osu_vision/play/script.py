"""A schedule as the plain data of a reply. Windows and WSL share it."""

from __future__ import annotations

from osu_vision.control.command import Command, Schedule


def write_schedule(schedule: Schedule) -> dict:
    """Turn a schedule into the plain data of a reply."""
    commands = schedule.commands
    return {
        "from_ms": schedule.from_ms,
        "x": [round(c.x, 2) for c in commands],
        "y": [round(c.y, 2) for c in commands],
        "pressed": [int(c.pressed) for c in commands],
        "press": [c.press for c in commands],
    }


def read_schedule(reply: dict) -> Schedule:
    """Turn the data of a reply back into a schedule, or refuse it."""
    columns = reply["x"], reply["y"], reply["pressed"], reply["press"]
    commands = [
        Command(float(x), float(y), bool(pressed), int(press))
        for x, y, pressed, press in zip(*columns, strict=True)
    ]
    if any(command.press < 0 for command in commands):
        raise ValueError("Unknown press in the schedule")
    return Schedule(int(reply["from_ms"]), commands)
