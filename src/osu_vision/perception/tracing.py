"""Follow the body of a slider to its end, one step after the other.

Each cell of a body only tells where the slider passes nearby, which can be
seen from there. So the far end of a long slider is found as well as a close
one. Points are complex frame pixels.
"""

from __future__ import annotations

from itertools import pairwise
from typing import NamedTuple

import numpy as np

from osu_vision.frame import (
    ARM_PX,
    ARMS,
    ARROW,
    BODY,
    HEIGHT,
    WAY_UNIT_PX,
    WIDTH,
)

MOST_STEPS = 60
LEAST_BODY = -2.0  # Log odds; a head or a crossing slider hides some of it.
ARRIVED_PX = 4.0  # A shorter step means that this is the end.
ARROW_CELLS = 3  # How far the arrow may be from the end that was found.


class Trace(NamedTuple):
    """The points of a slider after its start, and what waits at its end."""

    points: tuple[complex, ...]
    turns: float  # Log odds of a reverse arrow there.
    whole: bool  # Whether it was seen all the way.


def _cell(output: np.ndarray, point: complex) -> tuple[int, int]:
    stride = WIDTH / output.shape[-1]
    row = min(max(int(point.imag // stride), 0), output.shape[1] - 1)
    column = min(max(int(point.real // stride), 0), output.shape[2] - 1)
    return row, column


def _arrow(output: np.ndarray, end: complex) -> float:
    row, column = _cell(output, end)
    near = output[
        ARROW,
        max(row - ARROW_CELLS, 0) : row + ARROW_CELLS + 1,
        max(column - ARROW_CELLS, 0) : column + ARROW_CELLS + 1,
    ]
    return float(near.max())


def _arm_behind(walked: list[complex]) -> complex:
    """The point of the walk that is one arm before its end."""
    left = ARM_PX
    for here, before in pairwise(reversed(walked)):
        step = abs(before - here)
        if step >= left:
            return here + (before - here) * left / step
        left -= step
    return walked[0]


def trace(output: np.ndarray, start: complex, heading: complex) -> Trace:
    """Walk from a head or a ball, first in the direction of `heading`."""
    stride = WIDTH / output.shape[-1]
    here, whole = start, False
    walked = [start - heading / (abs(heading) or 1.0) * ARM_PX, start]
    for _ in range(MOST_STEPS):
        inside = 0 <= here.real < WIDTH and 0 <= here.imag < HEIGHT
        row, column = _cell(output, here)
        if not inside or output[BODY, row, column] < LEAST_BODY:
            break
        corner = complex(column, row) * stride
        arms = output[ARMS, row, column].astype(np.float64) * WAY_UNIT_PX
        sides = corner + complex(*arms[:2]), corner + complex(*arms[2:])
        # One of them leads back to where this walk came from.
        behind = _arm_behind(walked)
        onward = max(sides, key=lambda side: abs(side - behind))
        step, here = abs(onward - here), onward
        walked.append(here)
        if step < ARRIVED_PX:
            whole = True
            break
    return Trace(tuple(walked[2:]), _arrow(output, here), whole)
