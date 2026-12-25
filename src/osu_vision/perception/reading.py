"""Decode the maps of the network. Free of PyTorch, which Windows lacks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from osu_vision.frame import (
    APPROACH,
    BALL,
    DOUBT,
    HEAD,
    HIDDEN,
    IS_SLIDER,
    OFFSET_X,
    SIZE,
    SIZE_UNIT_PX,
    SPIN,
    WAY,
    WAY_PX,
    WAY_UNIT_PX,
    WIDTH,
)
from osu_vision.perception.tracing import trace

# More than dense AR0 scenes ever show; bounds the work on odd screens.
MOST_PEAKS = 32
GUESSED_PX = WAY_PX[2]  # Guesses are good up to here.
MOST_ASIDE = -10.0, 10.0  # In cells; notes of a stack move aside.
# Approach values at which a finished network knows its typical error.
BIAS_KNOTS = np.linspace(0.05, 0.95, 10)


class Network(Protocol):
    """Frames joined on their channels in, one map per output channel out."""

    lags_ms: tuple[float, ...]
    approach_bias: np.ndarray

    def __call__(self, pixels: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Way:
    """Where a slider goes from its head, or from its ball.

    Its steps lead to points further and further along, as x + iy in frame
    pixels from the start.
    """

    steps: tuple[complex, ...]
    turns: float  # Above 0 if the ball comes back from the end; log odds.
    whole: bool  # Whether the last step is known to be the end.


def agreed(ways: Sequence[Way]) -> Way:
    """Of whole readings of one slider, the one that most agree with."""
    ends = [way.steps[-1] for way in ways]
    across = np.median([end.real for end in ends])
    down = np.median([end.imag for end in ends])
    apart = [abs(end - complex(across, down)) for end in ends]
    nearest = ways[int(np.argmin(apart))]
    turns = float(np.mean([way.turns for way in ways]))
    return Way(nearest.steps, turns, True)


@dataclass(frozen=True)
class Detection:
    """Pixel position in the frame; approach runs 1 -> 0 at hit time.

    `doubt` is the error the network expects in its own approach reading.
    """

    x: float
    y: float
    score: float
    approach: float = 0.0
    is_slider: bool = False
    doubt: float = 0.02
    hidden: bool = False  # Without an approach circle, as with HD.
    radius: float = 18.0
    way: Way | None = None  # Of heads that look like sliders, and of balls.


def unbiased(reading: float, table: np.ndarray) -> float:
    """An approach without the typical error, listed at BIAS_KNOTS."""
    return reading - float(np.interp(reading, BIAS_KNOTS, table))


def _peaks(
    logits: np.ndarray, threshold: float
) -> list[tuple[int, int, float]]:
    highest = cv2.dilate(logits, np.ones((3, 3), np.uint8))
    enough = np.log(threshold / (1 - threshold))
    rows, columns = np.nonzero((logits >= highest) & (logits > enough))
    values = logits[rows, columns]
    best = np.argsort(-values)[:MOST_PEAKS]
    return [
        (int(rows[i]), int(columns[i]), float(1 / (1 + np.exp(-values[i]))))
        for i in best
    ]


def _way(output: np.ndarray, cell: np.ndarray, spot: complex) -> Way:
    """Along the body as far as it shows, else as the network guesses."""
    across, down = cell[WAY].reshape(-1, 2).T.astype(np.float64) * WAY_UNIT_PX
    guess = tuple((across + 1j * down).tolist())
    found = trace(output, spot, guess[0])
    steps = tuple(point - spot for point in found.points)
    if found.whole:
        return Way(steps, float(np.clip(found.turns, -4, 4)), True)
    followed = abs(steps[-1]) if steps else 0.0
    return Way(steps if followed > GUESSED_PX else guess, 0.0, False)


def decode(
    output: np.ndarray,
    threshold: float = 0.4,
    approach_bias: np.ndarray | None = None,
):
    """Turn one network output into heads, balls and a spinner flag."""
    stride = WIDTH / output.shape[-1]

    def approach_of(cell) -> float:
        reading = float(cell[APPROACH])
        if approach_bias is None:
            return reading
        return unbiased(reading, approach_bias[int(cell[HIDDEN] > 0)])

    def build(channel):
        found = []
        for row, column, score in _peaks(output[channel], threshold):
            cell = output[:, row, column]
            slides = channel == BALL or cell[IS_SLIDER] > 0
            dx, dy = np.clip(cell[OFFSET_X : OFFSET_X + 2], *MOST_ASIDE)
            x, y = float((column + dx) * stride), float((row + dy) * stride)
            found.append(
                Detection(
                    x,
                    y,
                    score,
                    approach_of(cell),
                    bool(cell[IS_SLIDER] > 0),
                    float(np.exp(np.clip(cell[DOUBT], -7, 0))),
                    bool(cell[HIDDEN] > 0),
                    float(cell[SIZE]) * SIZE_UNIT_PX,
                    _way(output, cell, complex(x, y)) if slides else None,
                )
            )
        return found

    return build(HEAD), build(BALL), bool(_peaks(output[SPIN], 0.5))
