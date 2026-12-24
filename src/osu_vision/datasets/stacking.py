"""Shift notes that share one place, the way osu! draws and judges them.

The shift grows with the number of notes stacked on top and depends on the
approach rate and circle size, so apply it after changing either of them.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from osu_vision.datasets.beatmap import SLIDER, SPINNER, Chart, HitObject

SAME_PLACE_PX = 3.0
SHIFT_PER_NOTE = 0.1  # Of the circle radius, up and to the left.


def _start(obj: HitObject) -> np.ndarray:
    return np.array([obj.x, obj.y])


def _end(obj: HitObject) -> np.ndarray:
    return _start(obj) if obj.kind != SLIDER else obj.position_at(obj.end_ms)


def _together(a, b) -> bool:
    return bool(np.hypot(*(a - b)) < SAME_PLACE_PX)


def _lower_run(objects, heights, slider: int, last: int):
    """Notes stacked on a slider's end fan out the other way."""
    drop = heights[last] - heights[slider] + 1
    tail = _end(objects[slider])
    for index in range(slider + 1, last + 1):
        if _together(tail, _start(objects[index])):
            heights[index] -= drop


def _stack_under(objects, heights, top: int, threshold_ms: float):
    """Walk back from one note and raise everything it lies on."""
    current = top
    on_slider = objects[top].kind == SLIDER
    for index in range(top - 1, -1, -1):
        below = objects[index]
        if below.kind == SPINNER:
            continue
        since = below.start_ms if on_slider else below.end_ms
        if objects[current].start_ms - since > threshold_ms:
            return
        here, tail = _start(objects[current]), _end(below)
        if not on_slider and below.kind == SLIDER and _together(tail, here):
            _lower_run(objects, heights, index, current)
            return
        if _together(tail if on_slider else _start(below), here):
            heights[index] = heights[current] + 1
            current = index


def stack_heights(chart: Chart) -> list[int]:
    objects = chart.objects
    heights = [0] * len(objects)
    threshold = chart.preempt_ms * chart.stack_leniency
    for top in range(len(objects) - 1, 0, -1):
        if heights[top] == 0 and objects[top].kind != SPINNER:
            _stack_under(objects, heights, top, threshold)
    return heights


def _shifted(obj: HitObject, by: float) -> HitObject:
    if by == 0:
        return obj
    path = None if obj.path is None else obj.path + np.float32(by)
    return replace(obj, x=obj.x + by, y=obj.y + by, path=path)


def stacked(chart: Chart) -> Chart:
    """Return the chart with every note where the game really puts it."""
    unit = -SHIFT_PER_NOTE * chart.radius
    objects = [
        _shifted(obj, height * unit)
        for obj, height in zip(
            chart.objects, stack_heights(chart), strict=True
        )
    ]
    return replace(chart, objects=objects)
