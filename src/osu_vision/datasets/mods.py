"""The classic play mods, as changes to a chart. Names follow osu!.

HR and EZ change the difficulty, DT and HT the speed. HD and FL change only
what can be seen, so the drawing code takes care of them.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from osu_vision.datasets.beatmap import Chart, HitObject, approach_rate_for

FIELD_HEIGHT = 384.0
SPEEDS = {"DT": 1.5, "HT": 0.75}


def split_mods(text: str) -> set[str]:
    """Read a name such as "HDDT"."""
    mods = {text[i : i + 2] for i in range(0, len(text), 2)}
    unknown = mods - {"HD", "HR", "DT", "EZ", "HT", "FL"}
    if unknown or {"HR", "EZ"} <= mods or {"DT", "HT"} <= mods:
        raise ValueError(f"Impossible mods: {text}")
    return mods


def with_mods(chart: Chart, text: str) -> Chart:
    mods = split_mods(text)
    if "HR" in mods:
        chart = _scaled(_flipped(chart), 1.3, 1.4)
    if "EZ" in mods:
        chart = _scaled(chart, 0.5, 0.5)
    for name in mods & SPEEDS.keys():
        chart = at_speed(chart, SPEEDS[name])
    return chart


def _scaled(chart: Chart, size: float, rest: float) -> Chart:
    return replace(
        chart,
        circle_size=min(10.0, chart.circle_size * size),
        approach_rate=min(10.0, chart.approach_rate * rest),
        overall_difficulty=min(10.0, chart.overall_difficulty * rest),
        drain_rate=min(10.0, chart.drain_rate * rest),
    )


def _flipped(chart: Chart) -> Chart:
    """HR turns the playfield upside down."""

    def flip(obj: HitObject) -> HitObject:
        path = obj.path
        if path is not None:
            path = path * np.array([1, -1], path.dtype) + np.array(
                [0, FIELD_HEIGHT], path.dtype
            )
        return replace(obj, y=FIELD_HEIGHT - obj.y, path=path)

    return replace(chart, objects=[flip(obj) for obj in chart.objects])


def at_speed(chart: Chart, speed: float) -> Chart:
    """Play faster or slower: everything in real milliseconds changes."""
    objects = [
        replace(obj, start_ms=obj.start_ms / speed, end_ms=obj.end_ms / speed)
        for obj in chart.objects
    ]
    return replace(
        chart,
        objects=objects,
        beat_ms=chart.beat_ms / speed,
        approach_rate=approach_rate_for(chart.preempt_ms / speed),
        clock_rate=chart.clock_rate * speed,
    )
