"""Align an Auto recording with its chart offline and make dense labels.

Labels only: neither the chart nor the alignment may reach live inference.
Times are capture-clock milliseconds relative to the first frame.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from osu_vision.datasets.beatmap import SPINNER, Chart
from osu_vision.datasets.labels import STRIDE
from osu_vision.datasets.scene import (
    Timeline,
    label_moment,
)
from osu_vision.datasets.style import OSU_CENTRE, lab_style
from osu_vision.frame import (
    CENTRE_X,
    CENTRE_Y,
    HEIGHT,
    OSU_PX_PER_PX,
    RING_LINE,
    WIDTH,
)

# Recordings made before December 25 show the playfield without a margin, and
# their place in the present frame.
OLD_WIDTH, OLD_HEIGHT = 256, 192
OLD_LEFT, OLD_TOP = 16, 12


def _in_frame(frames: np.ndarray) -> np.ndarray:
    """Put frames of the old, smaller crop where they lie in today's."""
    if frames.shape[1:3] != (OLD_HEIGHT, OLD_WIDTH):
        return frames
    below = HEIGHT - OLD_HEIGHT - OLD_TOP
    aside = WIDTH - OLD_WIDTH - OLD_LEFT
    margins = (0, 0), (OLD_TOP, below), (OLD_LEFT, aside), (0, 0)
    return np.pad(frames, margins)


def ignore_margin(target: np.ndarray, weight: np.ndarray) -> None:
    """Do not judge what the old crop did not show."""
    seen = np.zeros(target.shape[-2:], bool)
    rows = slice(OLD_TOP // STRIDE, (OLD_TOP + OLD_HEIGHT) // STRIDE)
    columns = slice(OLD_LEFT // STRIDE, (OLD_LEFT + OLD_WIDTH) // STRIDE)
    seen[rows, columns] = True
    target[..., ~seen] = 0
    weight[..., ~seen] = 0


def was_small(directory: str | Path) -> bool:
    """Whether a recording was made with the old crop."""
    with np.load(next(Path(directory).glob("frames_*.npz"))) as data:
        return data["frames"].shape[1:3] == (OLD_HEIGHT, OLD_WIDTH)


def load_recording(directory: str | Path) -> tuple[np.ndarray, np.ndarray]:
    frames, stamps = [], []
    for path in sorted(Path(directory).glob("frames_*.npz")):
        with np.load(path) as data:
            frames.append(_in_frame(data["frames"]))
            stamps.append(data["metadata"][:, 1])
    if not frames:
        raise ValueError(f"No recorded frames in {directory}")
    stamps = np.concatenate(stamps)
    return np.concatenate(frames), (stamps - stamps[0]) / 1e6


def find_cursor(frame: np.ndarray) -> tuple[float, float]:
    """Centre of the bright cyan cursor, or NaN when it is not visible."""
    b, g, r = frame.astype(np.int16).transpose(2, 0, 1)
    halo = (np.minimum(b, g) - r > 90) & (np.abs(b - g) < 70)
    halo = (halo & (np.minimum(b, g) > 170)).astype(np.uint8)
    count, _, stats, centres = cv2.connectedComponentsWithStats(halo)
    if count < 2:
        return np.nan, np.nan
    core = (frame.min(2) > 215) & (cv2.dilate(halo, np.ones((5, 5))) > 0)
    rows, columns = np.nonzero(core)
    if len(rows) > 2:
        return float(columns.mean()), float(rows.mean())
    return tuple(centres[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))])


def hide_cursor(frames: np.ndarray) -> np.ndarray:
    """Erase the Auto cursor, which rests on the next note to be hit."""
    hidden = frames.copy()
    for image in hidden:
        x, y = find_cursor(image)
        if np.isfinite(x):
            cv2.circle(image, (int(x), int(y)), 9, (0, 0, 0), -1)
    return hidden


def to_pixels(points):
    """osu! pixels -> frame pixels, as measured in the lab."""
    centred = np.asarray(points, np.float32) - OSU_CENTRE
    return centred / OSU_PX_PER_PX + (CENTRE_X, CENTRE_Y)


def align(frames, times, chart: Chart, step_ms=4.0) -> tuple[float, float]:
    """Return (chart time at first frame, median cursor error in pixels)."""
    cursor = np.array([find_cursor(f) for f in frames])
    seen = np.isfinite(cursor[:, 0])
    objects = [o for o in chart.objects if o.kind != SPINNER]
    starts = np.array([o.start_ms for o in objects])
    points = to_pixels([(o.x, o.y) for o in objects])
    best = (np.inf, 0.0)
    for offset in np.arange(starts[0] - times[-1], starts[-1], step_ms):
        query = starts - offset
        inside = (query > 200) & (query < times[-1] - 200)
        if inside.sum() < 12:
            continue
        x = np.interp(query[inside], times[seen], cursor[seen, 0])
        y = np.interp(query[inside], times[seen], cursor[seen, 1])
        error = np.median(
            np.hypot(x - points[inside, 0], y - points[inside, 1])
        )
        best = min(best, (float(error), float(offset)))
    return best[1], best[0]


def refine_with_approach(
    frames, times, chart: Chart, offset
) -> tuple[float, int]:
    """Correct the offset (ms) using measured approach-circle radii."""
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    unit = np.stack([np.cos(angles), np.sin(angles)]).astype(np.float32)
    radius = chart.radius / 2
    slope = 3 * RING_LINE * radius / chart.preempt_ms
    remaining, measured = [], []
    objects = [o for o in chart.objects if o.kind != SPINNER]
    starts = np.array([o.start_ms for o in objects])
    for frame, time in zip(frames, times, strict=True):
        bright = frame.max(2).astype(np.float32)
        window = time + offset + np.array([0.06, 0.65]) * chart.preempt_ms
        first, last = np.searchsorted(starts, window)
        for obj in objects[first:last]:
            dt = obj.start_ms - (time + offset)
            x, y = to_pixels((obj.x, obj.y))
            radii = (
                np.arange(-7, 7.1, 0.5).astype(np.float32)
                + RING_LINE * radius
                + slope * dt
            )
            values = cv2.remap(
                bright,
                (x + radii[:, None] * unit[0]).astype(np.float32),
                (y + radii[:, None] * unit[1]).astype(np.float32),
                cv2.INTER_LINEAR,
                borderValue=0,
            ).mean(1)
            if values.max() > 70 and values.max() > 2.2 * np.median(values):
                remaining.append(dt)
                measured.append(radii[values.argmax()])
    if len(remaining) < 40:
        return offset, len(remaining)
    remaining, measured = np.array(remaining), np.array(measured)
    fit = np.polyfit(remaining, measured, 1)
    keep = np.abs(measured - np.polyval(fit, remaining)) < 2
    for _ in range(5):
        fit = np.polyfit(remaining[keep], measured[keep], 1)
        keep = np.abs(measured - np.polyval(fit, remaining)) < 2
    return offset - (fit[1] - RING_LINE * radius) / fit[0], int(keep.sum())


def label_recording(times, chart: Chart, offset, hidden=False):
    """Dense targets and weights for every frame."""
    style = lab_style(np.random.default_rng(0), chart)
    style = replace(style, hidden=hidden)
    timeline = Timeline(chart)
    labels = [label_moment(timeline, t + offset, style) for t in times]
    return (
        np.stack([label.target for label in labels]).astype(np.float16),
        np.stack([label.weight for label in labels]).astype(np.uint8),
    )
