"""Replay pixels causally through the whole policy and score its presses.

The policy sees pixels and capture timestamps only; charts are ground truth.
Recorded pixels never react to the policy, so this is not gameplay.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from osu_vision.control.controller import Controller, Press
from osu_vision.datasets.autolabel import to_pixels
from osu_vision.datasets.beatmap import SLIDER, SPINNER, Chart, HitObject
from osu_vision.frame import OSU_PX_PER_PX
from osu_vision.perception.detector import Detection
from osu_vision.perception.perception import Perception

MATCH_MS = 150


@dataclass
class Replay:
    presses: list[Press]
    given_up: int  # Targets the cursor could not reach in time.
    balls: list[list[Detection]]  # Slider balls seen in each frame.
    path: np.ndarray = field(repr=False)  # Time, x and y of every command.

    def motion(self) -> dict[str, float]:
        """Peak cursor speed and acceleration, in osu! pixels.

        The cursor accelerates evenly within a step, so a step's mean speed is
        the speed at its middle. Steps are shorter where frames meet.
        """
        steps = np.diff(self.path, axis=0)
        elapsed = steps[:, 0]
        speed = steps[:, 1:] * OSU_PX_PER_PX / elapsed[:, None]
        between = (elapsed[1:] + elapsed[:-1]) / 2
        change = np.diff(speed, axis=0) / between[:, None]
        return {
            "speed_max_osu_px_ms": float(np.hypot(*speed.T).max()),
            "acceleration_max_osu_px_ms2": float(np.hypot(*change.T).max()),
        }


def replay(perception: Perception, frames, times) -> Replay:
    """Run the live pipeline causally at one command per millisecond."""
    controller = Controller()
    seen, path = [], []
    ends = [*times[1:], times[-1]]
    for frame, now, until in zip(frames, times, ends, strict=True):
        sight = perception.look(frame, now)
        seen.append(sight.balls)
        controller.observe(now, sight)
        for tick in np.arange(now, until, 1.0):
            command = controller.command(tick)
            path.append((tick, command.x, command.y))
    return Replay(
        controller.presses, len(controller.given_up), seen, np.array(path)
    )


@dataclass(frozen=True)
class Truth:
    """A chart on the clock of the replayed frames."""

    chart: Chart
    offset_ms: float
    begin_ms: float
    end_ms: float

    def hit_ms(self, obj: HitObject) -> float:
        return obj.start_ms - self.offset_ms

    def inside(self, time_ms: float) -> bool:
        return self.begin_ms + 300 < time_ms < self.end_ms - 200

    def objects(self) -> list[HitObject]:
        return [
            obj
            for obj in self.chart.objects
            if obj.kind != SPINNER and self.inside(self.hit_ms(obj))
        ]


@dataclass
class _Match:
    error_ms: float
    distance_px: float
    kind_is_right: bool


def _match(presses: list[Press], truth: Truth) -> list[_Match]:
    """Pair every object with its closest free press inside the circle."""
    radius, used, matches = truth.chart.radius / 2, set(), []
    for obj in truth.objects():
        x, y = to_pixels((obj.x, obj.y))
        hit = truth.hit_ms(obj)
        candidates = [
            (abs(press.at_ms - hit), index)
            for index, press in enumerate(presses)
            if index not in used
            and abs(press.at_ms - hit) < MATCH_MS
            and np.hypot(press.x - x, press.y - y) < radius
        ]
        if not candidates:
            continue
        index = min(candidates)[1]
        used.add(index)
        press = presses[index]
        distance = float(np.hypot(press.x - x, press.y - y))
        right = press.is_slider == (obj.kind == SLIDER)
        matches.append(_Match(press.at_ms - hit, distance, right))
    return matches


def _balls_followed(played: Replay, times, truth: Truth) -> float | None:
    """Share of slider frames in which a ball was found at its place."""
    sliders = [o for o in truth.chart.objects if o.kind == SLIDER]
    radius, found = truth.chart.radius / 2, []
    for now, balls in zip(times, played.balls, strict=True):
        chart_ms = now + truth.offset_ms
        for obj in sliders:
            if obj.start_ms + 30 < chart_ms < obj.end_ms - 30:
                x, y = to_pixels(obj.position_at(chart_ms))
                near = [np.hypot(b.x - x, b.y - y) < radius for b in balls]
                found.append(any(near))
    return float(np.mean(found)) if found else None


def _p50_p95(values) -> list[float] | None:
    if not len(values):
        return None
    return np.percentile(values, [50, 95]).round(2).tolist()


def score(played: Replay, times: np.ndarray, truth: Truth) -> dict:
    presses = [p for p in played.presses if truth.inside(p.at_ms)]
    # Presses on result screens are a separate problem from misplays.
    finish = truth.chart.objects[-1].end_ms - truth.offset_ms + 300
    playing = [p for p in presses if p.at_ms <= finish]
    matches = _match(playing, truth)
    errors = np.array([m.error_ms for m in matches])
    total = len(truth.objects())

    def share(window_ms: float) -> float:
        return float(np.sum(np.abs(errors) <= window_ms) / max(1, total))

    return {
        "objects": total,
        "matched": len(matches),
        "extra_clicks": len(playing) - len(matches),
        "given_up": played.given_up,
        "presses_after_map_end": len(presses) - len(playing),
        "within_great": share(truth.chart.great_window_ms),
        "within_od9_26ms": share(26),
        "within_od11_14ms": share(14),
        "timing_bias_ms": float(np.median(errors)) if len(errors) else None,
        "timing_abs_p50_p95_ms": _p50_p95(np.abs(errors)),
        "aim_error_osu_px_p50_p95": _p50_p95(
            [m.distance_px * OSU_PX_PER_PX for m in matches]
        ),
        "slider_kind_accuracy": float(
            np.mean([m.kind_is_right for m in matches])
        )
        if matches
        else None,
        "slider_ball_followed": _balls_followed(played, times, truth),
        **played.motion(),
    }
