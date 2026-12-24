"""How the game moves and fades things, measured on full-screen recordings.

Every time is in map milliseconds: DT and HT squeeze and stretch them. Each
function returns a size in circle radii and an opacity.
"""

from __future__ import annotations

import numpy as np

LIGHT_MS = 1400.0  # The coloured ring a hit leaves behind.
BURST_MS = 240.0
FOLLOW_MS = 180.0
SNAKE_SHARE = 1 / 3  # Of the approach time; then the whole slider shows.
# Notes stay darker until they can be hit, which is 400 ms early.
DIM, DIM_UNTIL_MS, UNDIM_MS = 195 / 255, 400.0, 100.0
POINT_GAP, POINT_LEAD_MS = 32.0, 800.0  # Osu pixels between follow points.


def _slowing(progress: float) -> float:
    left = 1 - min(1.0, max(0.0, progress))
    return 1 - left * left


def dim(remaining: float) -> float:
    ready = np.clip((DIM_UNTIL_MS - remaining) / UNDIM_MS, 0, 1)
    return float(DIM + (1 - DIM) * ready)


def light(elapsed: float) -> tuple[float, float]:
    """The ring grows, holds and then fades for a whole second."""
    size = 0.64 + 0.32 * _slowing(elapsed / 600)
    if elapsed < 400:
        return size, min(1.0, elapsed / 200)
    return size, max(0.0, (LIGHT_MS - elapsed) / 1000)


def burst(elapsed: float) -> tuple[float, float]:
    """A hit circle swells by 40% while it disappears."""
    return 1 + 0.4 * _slowing(elapsed / BURST_MS), 1 - elapsed / BURST_MS


def follow_circle(elapsed: float, ended: float) -> tuple[float, float]:
    """The ring around a held slider ball; `ended` counts from its end."""
    if ended > 0:
        return 1 - 0.25 * min(1.0, ended / 200), 1 - ended / 200
    grown = 0.55 + 0.45 * _slowing(elapsed / FOLLOW_MS)
    return grown, min(1.0, elapsed / 60)


def snaked(slider, now: float, preempt: float) -> tuple[float, float]:
    """Which share of the path shows: it grows in and is eaten up at last."""
    if now < slider.start_ms:
        shown = (preempt - (slider.start_ms - now)) / (preempt * SNAKE_SHARE)
        return 0.0, float(np.clip(shown, 0, 1))
    span = (slider.end_ms - slider.start_ms) / slider.slides
    if span <= 0 or now < slider.end_ms - span:
        return 0.0, 1.0
    gone = float(np.clip(1 - (slider.end_ms - now) / span, 0, 1))
    return (gone, 1.0) if slider.slides % 2 else (0.0, 1 - gone)


def follow_points(first, second, now: float, style) -> list[tuple]:
    """Dots that lead from one note to the next of its combo."""
    here = first.position_at(first.end_ms)
    way = np.array([second.x, second.y]) - here
    distance = float(np.hypot(*way))
    lead = POINT_LEAD_MS * min(1.0, style.map_preempt / 450) / style.rate
    dots = []
    for reached in np.arange(1.5 * POINT_GAP, distance - POINT_GAP, POINT_GAP):
        share = reached / distance
        passed = first.end_ms + share * (second.start_ms - first.end_ms)
        coming = (now - passed + lead) / style.fade_in
        going = 1 - (now - passed) / style.fade_in
        alpha = float(np.clip(min(coming, going), 0, 1))
        if alpha > 0:
            dots.append((here + share * way, alpha))
    return dots
