"""Endless practice charts: jumps, streams, tech and the rest, on demand.

Real charts to train on are few and downloading more needs the owner's OK, so
these are generated. A chart is a sequence of phrases on one beat; a family
decides which phrases are likely. The same seed always gives the same chart.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from osu_vision.datasets.beatmap import (
    CIRCLE,
    SLIDER,
    SPINNER,
    Chart,
    HitObject,
    slider_path,
)

FIELD = np.array([512.0, 384.0])
MARGIN = 24.0
SPINNER_MS = 300.0, 6000.0  # From the shortest to a long one.


@dataclass(frozen=True)
class Level:
    """How hard a chart is: tempo, distances and slider speed."""

    bpm: tuple[float, float]
    jump_px: tuple[float, float]
    stream_px: tuple[float, float]
    slider_px_beat: tuple[float, float]


EASY = Level((90, 150), (60, 180), (12, 30), (90, 200))
HARD = Level((160, 290), (140, 330), (10, 65), (140, 380))


class Writer:
    """Append objects while walking over the playfield in time."""

    def __init__(self, rng: np.random.Generator, level: Level, start_ms=0.0):
        self.rng, self.level = rng, level
        self.beat_ms = 60_000 / rng.uniform(*level.bpm)
        self.now = start_ms
        self.spot = rng.uniform((100, 80), (412, 304))
        self.heading = rng.uniform(0, 2 * np.pi)
        self.objects: list[HitObject] = []
        self._new_combo = True

    def wait(self, beats: float) -> None:
        self.now += beats * self.beat_ms

    def new_combo(self) -> None:
        self._new_combo = True

    def _combo(self) -> bool:
        flag, self._new_combo = self._new_combo, False
        return flag

    def move(self, distance: float, turn: float) -> None:
        """Step to a new spot, turning back at the edge of the field."""
        self.heading += turn
        goal = self.spot
        for _ in range(12):
            step = np.array([np.cos(self.heading), np.sin(self.heading)])
            goal = self.spot + distance * step
            if (goal >= MARGIN).all() and (goal <= FIELD - MARGIN).all():
                break
            self.heading += self.rng.uniform(0.4, 1.2)
        self.spot = np.clip(goal, MARGIN, FIELD - MARGIN)

    def circle(self) -> None:
        x, y = map(float, self.spot)
        self.objects.append(
            HitObject(CIRCLE, x, y, self.now, self.now, self._combo())
        )

    def slider(self, beats: float, length: float, slides=1, bend=0.0) -> None:
        """Add a slider whose whole duration is `beats`, and stay on it."""
        step = np.array([np.cos(self.heading), np.sin(self.heading)])
        side = np.array([-step[1], step[0]])
        # Turn towards the centre when the body would leave the field.
        if ((self.spot + step * length - FIELD / 2) * step).sum() > 200:
            step, side = -step, -side
        middle = self.spot + step * length / 2 + side * bend * length
        end = self.spot + step * length
        curve = "B" + "".join(
            f"|{p[0]:.1f}:{p[1]:.1f}" for p in np.clip([middle, end], 0, FIELD)
        )
        path = slider_path(curve, self.spot.round(1), length)
        x, y = map(float, self.spot.round(1))
        end_ms = self.now + beats * self.beat_ms
        self.objects.append(
            HitObject(
                SLIDER, x, y, self.now, end_ms, self._combo(), path, slides
            )
        )
        self.spot = path[-1 if slides % 2 else 0].astype(np.float64)
        self.now = end_ms

    def spinner(self, beats: float) -> None:
        end = self.now + beats * self.beat_ms
        self.objects.append(HitObject(SPINNER, 256, 192, self.now, end, True))
        self.now = end


def jumps(w: Writer) -> None:
    """Circles far apart on halves of the beat, in a few usual shapes."""
    turn = w.rng.choice([np.pi, 2 * np.pi / 3, np.pi / 2, 4 * np.pi / 5, 0.0])
    distance = w.rng.uniform(*w.level.jump_px)
    gap = w.rng.choice([0.5, 1.0, 1 / 3], p=[0.75, 0.15, 0.1])
    for _ in range(w.rng.integers(4, 13)):
        w.circle()
        wobble = w.rng.normal(0, 0.15) if turn else w.rng.uniform(0, 6.3)
        w.move(distance * w.rng.uniform(0.8, 1.2), turn + wobble)
        w.wait(gap)


def stream(w: Writer) -> None:
    """A long run of quarter notes along a slowly turning curve."""
    spacing = w.rng.uniform(*w.level.stream_px)
    turn = w.rng.normal(0, 0.12)
    for _ in range(w.rng.integers(12, 41)):
        w.circle()
        w.move(spacing, turn + w.rng.normal(0, 0.03))
        w.wait(0.25)
    w.wait(0.25)


def burst(w: Writer) -> None:
    """Three to seven quarter notes, then a jump."""
    spacing = w.rng.uniform(0, w.level.stream_px[1] / 2)
    for _ in range(w.rng.choice([3, 5, 7])):
        w.circle()
        w.move(spacing, 0.0)
        w.wait(0.25)
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(1.5, 4.7))
    w.wait(0.25)


def stack(w: Writer) -> None:
    """Notes on exactly one place."""
    gap = w.rng.choice([0.25, 0.5, 1.0])
    for _ in range(w.rng.integers(2, 7)):
        w.circle()
        w.wait(gap)
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))


def kick_sliders(w: Writer) -> None:
    """Very short sliders, each a quarter note long."""
    distance = w.rng.uniform(*w.level.jump_px) * 0.7
    for _ in range(w.rng.integers(3, 9)):
        w.slider(0.25, w.rng.uniform(25, 70))
        w.move(distance, w.rng.uniform(1.8, 4.5))
        w.wait(0.25)


def buzz_slider(w: Writer) -> None:
    """One tiny slider going back and forth."""
    slides = int(w.rng.integers(2, 8))
    w.slider(slides * w.rng.choice([0.25, 0.125]), 32.0, slides)
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))
    w.wait(0.5)


def long_sliders(w: Writer) -> None:
    for _ in range(w.rng.integers(1, 5)):
        beats = w.rng.choice([0.5, 1.0, 1.5, 2.0])
        speed = w.rng.uniform(*w.level.slider_px_beat)
        slides = int(w.rng.choice([1, 1, 1, 2, 3]))
        length = float(np.clip(speed * beats / slides, 40, 420))
        w.slider(beats, length, slides, w.rng.uniform(-0.4, 0.4))
        w.move(w.rng.uniform(20, w.level.jump_px[1]), w.rng.uniform(-1.5, 1.5))
        w.wait(0.5)


def extreme_sliders(w: Writer) -> None:
    """Sliders that last for seconds, or cross the field in a moment.

    Real charts have few of either, so they would hardly be practised.
    """
    if w.rng.random() < 0.5:
        slides = int(w.rng.choice([1, 1, 2, 4]))
        length = w.rng.uniform(150, 420)
        lasts_ms = w.rng.uniform(1200, 4000)
    else:
        slides = int(w.rng.choice([1, 1, 1, 2]))
        length = w.rng.uniform(220, 400)
        lasts_ms = slides * length / w.rng.uniform(1.2, 3.0)
    w.slider(lasts_ms / w.beat_ms, length, slides, w.rng.uniform(-0.5, 0.5))
    w.move(w.rng.uniform(*w.level.jump_px), w.rng.uniform(0, 6.3))
    w.wait(w.rng.choice([0.5, 1.0]))


def tech(w: Writer) -> None:
    """Changing rhythm, spacing and slider speed on almost every note."""
    for _ in range(w.rng.integers(5, 14)):
        gap = w.rng.choice([0.25, 1 / 3, 1 / 6, 0.5, 0.75, 0.125, 1.0])
        if gap >= 0.25 and w.rng.random() < 0.45:
            speed = w.rng.uniform(80, 1.6 * w.level.slider_px_beat[1])
            length = float(np.clip(speed * gap, 25, 380))
            w.slider(gap, length, bend=w.rng.uniform(-0.6, 0.6))
            gap = w.rng.choice([0.25, 0.5])
        else:
            w.circle()
        # Short gaps stay close, so that a hand could still play them.
        reach = w.level.jump_px[1] * min(1.0, gap * w.beat_ms / 150)
        w.move(w.rng.uniform(0, reach), w.rng.uniform(0, 6.3))
        w.wait(gap)


def rest(w: Writer) -> None:
    if w.rng.random() < 0.15:
        w.spinner(float(w.rng.choice([4, 8])))
        w.wait(1)
    w.wait(float(w.rng.choice([1, 2, 4])))


Phrase = Callable[[Writer], None]
FAMILIES: dict[str, dict[Phrase, float]] = {
    "jump": {jumps: 0.85, stack: 0.05, long_sliders: 0.1},
    "stream": {stream: 0.75, burst: 0.2, jumps: 0.05},
    "tech": {tech: 0.6, kick_sliders: 0.15, buzz_slider: 0.15, burst: 0.1},
    "stack": {stack: 0.7, burst: 0.2, jumps: 0.1},
    "slider": {long_sliders: 0.65, kick_sliders: 0.2, buzz_slider: 0.15},
    "extreme slider": {extreme_sliders: 0.85, jumps: 0.15},
    "mixed": {
        jumps: 0.22,
        stream: 0.12,
        burst: 0.14,
        stack: 0.12,
        kick_sliders: 0.1,
        buzz_slider: 0.06,
        long_sliders: 0.12,
        tech: 0.12,
    },
}


@dataclass(frozen=True)
class Difficulty:
    approach_rate: float = 9.0
    circle_size: float = 4.0
    overall_difficulty: float = 8.0


def practice_chart(
    family: str,
    rng: np.random.Generator,
    seconds: float,
    level: Level = HARD,
    difficulty: Difficulty | None = None,
) -> Chart:
    """Generate `seconds` of one family, starting at chart time zero."""
    difficulty = difficulty or Difficulty()
    phrases, chances = zip(*FAMILIES[family].items(), strict=True)
    writer = Writer(rng, level)
    while writer.now < seconds * 1000:
        writer.new_combo()
        phrases[rng.choice(len(phrases), p=chances)](writer)
        if rng.random() < 0.2:
            rest(writer)
    return Chart(
        family,
        difficulty.circle_size,
        difficulty.approach_rate,
        difficulty.overall_difficulty,
        writer.objects,
        beat_ms=writer.beat_ms,
    )


def with_spinner(chart: Chart, rng: np.random.Generator) -> Chart:
    """Put a spinner somewhere in a chart, instead of the notes there."""
    first, last = chart.objects[0].start_ms, chart.objects[-1].end_ms
    start = float(rng.uniform(first, last))
    end = start + float(np.exp(rng.uniform(*np.log(SPINNER_MS))))
    spinner = HitObject(SPINNER, 256, 192, start, end, True)
    # A note may come right after the end, or a beat later.
    until = end + rng.uniform(20, 500)
    others = [
        obj
        for obj in chart.objects
        if obj.end_ms < start - 100 or obj.start_ms > until
    ]
    order = sorted([*others, spinner], key=lambda obj: obj.start_ms)
    return replace(chart, objects=order)
