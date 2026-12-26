"""Training examples: a few consecutive frames and the labels of the newest.

Every example is drawn fresh from a seed. Most come from generated practice
charts, some from the real charts that training may read.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import islice

import numpy as np

from osu_vision.datasets import drawing
from osu_vision.datasets.beatmap import CIRCLE, SPINNER, Chart
from osu_vision.datasets.interface import Interface, render_menu
from osu_vision.datasets.labels import Labels
from osu_vision.datasets.mods import SPEEDS, at_speed
from osu_vision.datasets.patterns import (
    EASY,
    HARD,
    practice_chart,
    with_spinner,
)
from osu_vision.datasets.scene import (
    Painter,
    Play,
    Timeline,
    label_moment,
)
from osu_vision.datasets.stacking import stacked
from osu_vision.datasets.style import Style, fit_chart, sample_style
from osu_vision.frame import HEIGHT, HISTORY_LAGS_MS, WIDTH

MENU_SHARE, REAL_CHART_SHARE = 0.06, 0.4
LIGHT_SHARE, LIGHT_RADIUS = 0.12, (74.0, 135.0)  # The FL mod.
BREAK_SHARE = 0.06  # Moments with an empty field and only the cursor.
SPINNER_SHARE = 0.1  # Charts that get one, on top of those that have some.
# Crowded charts are the hard ones, so they are drawn more often.
FAMILY_SHARES = {
    "jump": 0.1,
    "stream": 0.2,
    "tech": 0.13,
    "stack": 0.24,
    "slider": 0.09,
    "extreme slider": 0.06,
    "mixed": 0.18,
}
MOMENTS_PER_CHART = 5
SECONDS_PER_CHART = 8.0


@dataclass(frozen=True)
class Clip:
    """Frames side by side in the channel axis, newest first."""

    pixels: np.ndarray
    labels: Labels


class WanderingCursor:
    """A cursor that may sit on any visible object, or anywhere else."""

    def __init__(self, rng: np.random.Generator, spots: np.ndarray):
        self.visible = rng.random() < 0.85
        self.point = rng.uniform((0, 0), (WIDTH, HEIGHT))
        if len(spots) and rng.random() < 0.5:
            self.point = spots[rng.integers(len(spots))] + rng.normal(0, 5, 2)
        # Pixels per ms. In breaks it rests, and must not look like a note.
        self.velocity = rng.normal(0, 0.35, 2) * (rng.random() < 0.75)
        self.trail_ms = rng.uniform(10, 45)

    def at(self, lag_ms: float) -> np.ndarray:
        return self.point - self.velocity * lag_ms

    def draw(self, image, lag_ms: float) -> None:
        if self.visible:
            point = self.at(lag_ms)
            before = point - self.velocity * self.trail_ms
            drawing.cursor(image, point, before)


def sample_lags(rng: np.random.Generator) -> list[float]:
    """Capture is uneven, and a fresh stream has no older frames yet."""
    if rng.random() < 0.04:
        return [0.0] * len(HISTORY_LAGS_MS)
    return [
        lag + rng.uniform(-8, 8) if lag else 0.0 for lag in HISTORY_LAGS_MS
    ]


def menu_clip(rng: np.random.Generator) -> Clip:
    image, cursor = render_menu(rng), WanderingCursor(rng, np.empty((0, 2)))
    frames = []
    for lag in sample_lags(rng):
        frame = image.copy()
        cursor.draw(frame, lag)
        frames.append(frame)
    return Clip(np.concatenate(frames, 2), Labels())


def _excerpt(chart: Chart, rng: np.random.Generator) -> Chart:
    """A few seconds of a longer chart, so that drawing stays quick."""
    first = int(rng.integers(max(1, len(chart.objects) - 8)))
    until = chart.objects[first].start_ms + SECONDS_PER_CHART * 1000
    chosen = [o for o in chart.objects[first:] if o.start_ms < until]
    return replace(chart, objects=chosen)


def sample_chart(
    charts: list[Chart], style: Style, rng: np.random.Generator
) -> Chart:
    if charts and rng.random() < REAL_CHART_SHARE:
        chart = _excerpt(charts[rng.integers(len(charts))], rng)
        if rng.random() < 0.4:
            chart = at_speed(chart, rng.choice(list(SPEEDS.values())))
    else:
        # Slow approach rates belong to easier charts, but not always.
        hard = rng.random() < (0.7 if style.preempt < 900 else 0.35)
        family = rng.choice(
            list(FAMILY_SHARES), p=list(FAMILY_SHARES.values())
        )
        level = HARD if hard else EASY
        chart = practice_chart(family, rng, SECONDS_PER_CHART, level)
    if rng.random() < SPINNER_SHARE:
        chart = with_spinner(chart, rng)
    return stacked(fit_chart(chart, style))


def sample_play(timeline: Timeline, rng: np.random.Generator) -> Play:
    """Hits land around the right time; some notes are left standing."""
    play = Play(timeline)
    count = len(play.gone_ms)
    play.gone_ms += rng.normal(0, 7, count)
    if rng.random() < 0.3:
        late = rng.random(count) < 0.3
        play.gone_ms[late] += rng.uniform(0, 130, int(late.sum()))
        play.missed = late & (rng.random(count) < 0.5)
    play.holding = rng.random() < 0.7
    play.first_visible = rng.random() < 0.8
    return play


def _moment(timeline: Timeline, style: Style, rng) -> float:
    objects = timeline.chart.objects
    if rng.random() < BREAK_SHARE:
        return objects[-1].end_ms + rng.uniform(150, 900)
    spinners = [obj for obj in objects if obj.kind == SPINNER]
    if spinners and rng.random() < 0.5:
        anchor = spinners[rng.integers(len(spinners))]
        return rng.uniform(anchor.start_ms - 150, anchor.end_ms + 150)
    anchor = objects[rng.integers(len(objects))]
    if rng.random() < 0.25 and anchor.kind != CIRCLE:
        return rng.uniform(anchor.start_ms, anchor.end_ms)
    return anchor.start_ms - rng.uniform(-60, style.preempt * 0.9)


def chart_clip(timeline: Timeline, style: Style, rng) -> Clip:
    now, play = _moment(timeline, style, rng), sample_play(timeline, rng)
    spots = [
        style.to_pixels((shown.obj.x, shown.obj.y))
        for shown in timeline.near(now, style.preempt)
    ]
    interface, cursor = Interface(rng), WanderingCursor(rng, np.array(spots))
    light = 0.0
    if rng.random() < LIGHT_SHARE:
        light = style.scale * rng.uniform(*LIGHT_RADIUS)
    behind_ms = rng.uniform(0, 80)  # The light follows with a delay.
    dimmed = play.holding and timeline.slides(now)
    frames = []
    for lag in sample_lags(rng):
        frame = Painter(timeline, now - lag, style, play).paint()
        if light:
            spot = cursor.at(lag + behind_ms)
            drawing.spotlight(frame, spot, light, dimmed)
        interface.draw(frame)
        cursor.draw(frame, lag)
        frames.append(interface.finish(frame))
    labels = label_moment(timeline, now, style, play)
    if light:
        labels.darken(cursor.at(behind_ms), light)
    return Clip(np.concatenate(frames, 2), labels)


def sample_clips(
    charts: list[Chart], count: int, rng: np.random.Generator
) -> Iterator[Clip]:
    """One after the other, since many of them together are large."""
    return islice(_endless_clips(charts, rng), count)


def _endless_clips(
    charts: list[Chart], rng: np.random.Generator
) -> Iterator[Clip]:
    while True:
        if rng.random() < MENU_SHARE:
            for _ in range(MOMENTS_PER_CHART):
                yield menu_clip(rng)
            continue
        style = sample_style(rng)
        timeline = Timeline(sample_chart(charts, style, rng))
        for _ in range(MOMENTS_PER_CHART):
            yield chart_clip(timeline, style, rng)
