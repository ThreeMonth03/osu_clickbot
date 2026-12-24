"""Save training state so that switching the computer off costs little.

A save is complete or absent: it is written next to the target, flushed to
disk and then renamed. The save before it is kept too, in case the newest one
is damaged all the same.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch


def _previous(path: Path) -> Path:
    return path.with_name(path.name + ".previous")


def save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as target:
        torch.save(state, target)
        target.flush()
        os.fsync(target.fileno())
    if path.exists():
        path.replace(_previous(path))
    partial.replace(path)


def load(path: Path) -> dict | None:
    """Return the newest readable state, or None when there is none."""
    for candidate in (path, _previous(path)):
        if not candidate.exists():
            continue
        try:
            return torch.load(candidate, map_location="cpu", weights_only=True)
        except (RuntimeError, EOFError, ValueError, OSError) as error:
            print(f"Ignoring damaged checkpoint {candidate}: {error}")
    return None


def remove(path: Path) -> None:
    path.unlink(missing_ok=True)
    _previous(path).unlink(missing_ok=True)
