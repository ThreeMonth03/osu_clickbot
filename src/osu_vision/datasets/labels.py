"""Dense detector targets for one moment of a chart."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from osu_vision.frame import (
    APPROACH,
    ARM_PX,
    ARMS,
    ARROW,
    BALL,
    BODY,
    CHANNELS,
    HEAD,
    HEIGHT,
    HIDDEN,
    IS_SLIDER,
    MAPS,
    OFFSET_X,
    OFFSET_Y,
    SIZE,
    SIZE_UNIT_PX,
    SPIN,
    TURNS,
    WAY,
    WAY_UNIT_PX,
    WIDTH,
)

STRIDE = 2  # Frame pixels per cell; stream notes can be 5 pixels apart.
# Notes of a stack are 1 or 2 pixels apart, too close for peaks of their own.
# The later ones move aside to a free cell, and their offsets point back.
FREE_CELLS, MOST_MOVES = 2, 4
CROWD_WEIGHT = 4  # Few notes are stacked, and they are the hard ones.
# Notes of a tight stream lie 2 to 4 cells apart. Wide peaks would run into
# each other there, and the network would take three notes for two.
PEAK, NARROWEST, OF_THE_GAP = 1.4, 0.7, 0.4
STREAM_CELLS, STREAM_WEIGHT = 5, 2
ROWS, COLUMNS = HEIGHT // STRIDE, WIDTH // STRIDE
# The cells around a point on a slider, the closest last.
BODY_CELLS = 1.5
_BESIDE = sorted(
    (
        (row, column)
        for row in range(-1, 2)
        for column in range(-1, 2)
        if np.hypot(row, column) <= BODY_CELLS
    ),
    key=lambda cell: -np.hypot(*cell),
)
_YY, _XX = np.mgrid[:ROWS, :COLUMNS].astype(np.float32)


def _around(cell, reach: int) -> tuple[slice, slice]:
    row, column = cell
    return (
        slice(max(0, row - reach), row + reach + 1),
        slice(max(0, column - reach), column + reach + 1),
    )


def _importance(gap_px: float) -> int:
    """How much a head counts, by the distance of the closest other one."""
    if gap_px < FREE_CELLS * STRIDE:
        return CROWD_WEIGHT
    return STREAM_WEIGHT if gap_px < STREAM_CELLS * STRIDE else 1


# In light radii: where notes get hard to see, where the target ends, darkness.
LIGHT_ENDS = 1.18, 1.28, 1.4


class WayAhead(NamedTuple):
    """Where a slider ball goes from here: see `frame.WAY`."""

    steps: np.ndarray  # Frame pixels from the ball, one row per distance.
    turns: bool


class Labels:
    """Target channels, and weights of the heatmaps, 0 for "do not judge"."""

    def __init__(self, radius: float = 0.0):
        self._size = radius / SIZE_UNIT_PX  # All notes share one.
        self._heads: list[tuple[np.ndarray, np.ndarray]] = []
        self.target = np.zeros((CHANNELS, ROWS, COLUMNS), np.float32)
        self.weight = np.ones((MAPS.stop, ROWS, COLUMNS), np.float32)

    def _cell(self, point) -> tuple[int, int] | None:
        """Row and column of a frame position, or None off-screen."""
        column = int(np.floor(float(point[0]) / STRIDE))
        row = int(np.floor(float(point[1]) / STRIDE))
        inside = 0 <= column < COLUMNS and 0 <= row < ROWS
        return (row, column) if inside else None

    def _peak(self, channel, cell, sigma=PEAK):
        row, column = cell
        rows, columns = _around(cell, int(3 * sigma) + 1)
        gap = (_XX[rows, columns] - column) ** 2
        gap += (_YY[rows, columns] - row) ** 2
        layer = self.target[channel, rows, columns]
        np.maximum(layer, np.exp(-gap / (2 * sigma**2)), out=layer)
        self.target[channel, row, column] = 1

    def _offset(self, cell, point):
        row, column = cell
        self.target[OFFSET_X, row, column] = point[0] / STRIDE - column
        self.target[OFFSET_Y, row, column] = point[1] / STRIDE - row

    def _way(self, cell, way: WayAhead | None):
        if way is not None:
            row, column = cell
            steps = way.steps.ravel() / WAY_UNIT_PX
            self.target[WAY, row, column] = steps
            self.target[TURNS, row, column] = way.turns

    def ignore_head(self, point):
        """The object is there, but too faint to demand an answer."""
        cell = self._cell(point)
        if cell:
            self.weight[HEAD][_around(cell, 3)] = 0

    def _free_cell(self, point) -> tuple[int, int] | None:
        """The cell of a head, or the next free one if others are close.

        It moves away from the note it covers, so the picture alone tells
        the network where to put each one.
        """
        own = self._cell(point)
        if own is None:
            return None
        cell, point = np.array(own), np.asarray(point, np.float64)
        for _ in range(MOST_MOVES + 1):
            blocking = [
                (taken, spot)
                for taken, spot in self._heads
                if np.abs(taken - cell).max() < FREE_CELLS
            ]
            if not blocking:
                inside = 0 <= cell[0] < ROWS and 0 <= cell[1] < COLUMNS
                return (int(cell[0]), int(cell[1])) if inside else None
            taken, spot = blocking[-1]
            away = (point - spot)[::-1]  # Rows first.
            longest = np.abs(away).max()
            away = away / longest if longest > 0.5 else np.ones(2)
            cell = taken + np.round(FREE_CELLS * away).astype(int)
        return None

    def head(self, point, approach: float, way: WayAhead | None, hidden=False):
        """Mark a head, a slider's with its way.

        Call for the earliest first: it keeps its place.
        """
        cell = self._free_cell(point)
        if not cell:
            return
        self._heads.append((np.array(cell), np.array(point, np.float64)))
        self._offset(cell, point)
        self.target[APPROACH][cell] = approach
        self.target[IS_SLIDER][cell] = way is not None
        self._way(cell, way)
        self.target[HIDDEN][cell] = hidden
        self.target[SIZE][cell] = self._size

    def draw_heads(self) -> None:
        """Mark the cells of all heads, once every one has its place."""
        for cell, _ in self._heads:
            # A fainter note close by must not silence any of them.
            self.weight[HEAD][_around(cell, 1)] = 1
        for index, (cell, spot) in enumerate(self._heads):
            others = self._heads[:index] + self._heads[index + 1 :]
            apart = min((np.hypot(*(c - cell)) for c, _ in others), default=9)
            gap = min((np.hypot(*(s - spot)) for _, s in others), default=99)
            sigma = float(np.clip(OF_THE_GAP * apart, NARROWEST, PEAK))
            self._peak(HEAD, tuple(cell), sigma)
            # The cells between two notes count as much as the notes do.
            around = self.weight[HEAD][_around(cell, 1)]
            np.maximum(around, _importance(gap), out=around)

    def ball(self, point, way: WayAhead | None = None):
        cell = self._cell(point)
        if cell:
            self._peak(BALL, cell)
            self._way(cell, way)
            self._offset(cell, point)  # A head in this cell overwrites it.

    def arrow(self, point, clear: bool):
        """A sign that the slider comes back from here."""
        cell = self._cell(point)
        if cell and clear:
            self._peak(ARROW, cell)
        elif cell:
            self.weight[ARROW][_around(cell, 3)] = 0

    def body(self, points, clear: bool):
        """The visible part of a slider, as many points along its middle.

        Call for the latest first: the earlier ones are drawn above it.
        """
        points = np.asarray(points, np.float64)
        steps = np.hypot(*np.diff(points, axis=0).T)
        passed = np.append(0.0, np.cumsum(steps))
        length = passed[-1]
        if length <= 0:
            return

        def along(distances):
            axes = [np.interp(distances, passed, axis) for axis in points.T]
            return np.column_stack(axes)

        marks = np.linspace(0, length, int(np.ceil(length / STRIDE * 1.5)) + 1)
        cells = np.floor(along(marks) / STRIDE).astype(int)[:, ::-1]
        ends = np.hstack([along(marks - ARM_PX), along(marks + ARM_PX)])
        for beside in _BESIDE:
            rows, columns = (cells + beside).T
            inside = (rows >= 0) & (rows < ROWS)
            inside &= (columns >= 0) & (columns < COLUMNS)
            rows, columns = rows[inside], columns[inside]
            self.weight[BODY, rows, columns] = clear
            if clear:
                here = np.stack([columns, rows, columns, rows]) * STRIDE
                arms = (ends[inside].T - here) / WAY_UNIT_PX
                self.target[ARMS, rows, columns] = arms
                self.target[BODY, rows, columns] = 1

    def darken(self, centre, radius: float):
        """With FL nothing outside the light can be asked for."""
        across = _XX * STRIDE + 1 - centre[0]
        apart = np.hypot(across, _YY * STRIDE + 1 - centre[1]) / radius
        self.target[MAPS, apart > LIGHT_ENDS[1]] = 0
        faint = (apart > LIGHT_ENDS[0]) & (apart < LIGHT_ENDS[2])
        self.weight[:, faint] = 0

    def spinner(self, point):
        cell = self._cell(point)
        if cell:
            self._peak(SPIN, cell, sigma=4)
