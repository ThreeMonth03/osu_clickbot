"""Match Auto recordings with their charts, to label every frame.

New recordings of any map in data/beatmaps are matched automatically: only the
right difficulty lines up with the Auto cursor.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from osu_vision.datasets.autolabel import (
    align,
    ignore_margin,
    label_recording,
    load_recording,
    refine_with_approach,
    was_small,
)
from osu_vision.datasets.beatmap import (
    CIRCLE,
    Chart,
    HitObject,
    load_archive,
)
from osu_vision.datasets.mods import split_mods, with_mods
from osu_vision.datasets.stacking import stacked
from osu_vision.paths import BEATMAPS, CALIBRATION, CAPTURED, LABELED

MY_LOVE, CALIBRATION_RUN = "rafis_my_love_01", "rafis_calibration_01"
# The share of each recording, from its start, that training may read.
# Two full-screen recordings stay unread: another map with EZ, and another
# difficulty. So does FL, where the light would need labels too.
TRAINED_SHARE = {
    MY_LOVE: 0.6,
    "fhd_4dim": 0.4,
    "fhd_4dim_HD": 0.4,
    "fhd_4dim_DT": 0.4,
    "fhd_4dim_HR": 0.4,
}
WORST_CURSOR_ERROR_PX = 2.5
# Approach circles correct the cursor match by -2.1 to -5.1 ms at AR9 and up:
# the cursor of Auto is close to a note before it is due. HD hides the circles
# and FL most of them, so their recordings, at AR9, get this much.
UNSEEN_CORRECTION_MS = -5.0


def calibration_chart() -> Chart:
    data = json.loads((CALIBRATION / "vision_calibration.json").read_text())
    pairs = zip(data["positions"], data["hit_times_ms"], strict=True)
    objects = [HitObject(CIRCLE, x, y, t, t, True) for (x, y), t in pairs]
    return Chart(
        "calibration", data["circle_size"], data["approach_rate"], 8, objects
    )


@dataclass(frozen=True)
class Played:
    """The map and mods of one Auto recording."""

    archive: str
    difficulty: str
    mods: str = ""

    def __call__(self) -> Chart:
        charts = load_archive(BEATMAPS / self.archive)
        chart = next(c for c in charts if f"[{self.difficulty}]" in c.name)
        return stacked(with_mods(chart, self.mods))


FREEDOM_DIVE, FOUR = "39804.osz", "FOUR DIMENSIONS"
KNOWN: dict[str, Callable[[], Chart]] = {
    MY_LOVE: Played("163112.osz", "Normal"),
    CALIBRATION_RUN: calibration_chart,
    # Full screen, 1920x1080.
    "fhd_another": Played(FREEDOM_DIVE, "Another"),
    "fhd_4dim": Played(FREEDOM_DIVE, FOUR),
    "fhd_4dim_HD": Played(FREEDOM_DIVE, FOUR, "HD"),
    "fhd_4dim_DT": Played(FREEDOM_DIVE, FOUR, "DT"),
    "fhd_4dim_HR": Played(FREEDOM_DIVE, FOUR, "HR"),
    "fhd_4dim_FL": Played(FREEDOM_DIVE, FOUR, "FL"),
    "fhd_my_love_insane_EZ": Played("163112.osz", "Insane", "EZ"),
}


def mods_of(name: str) -> set[str]:
    played = KNOWN.get(name)
    return split_mods(played.mods) if isinstance(played, Played) else set()


def find_chart(frames, times) -> Chart:
    """Pick the chart the Auto cursor follows; refuse ambiguous matches."""
    charts = [
        chart
        for path in sorted(BEATMAPS.glob("*.osz"))
        for chart in map(stacked, load_archive(path))
    ]
    scored = sorted(
        (align(frames, times, chart, step_ms=8.0)[1], index)
        for index, chart in enumerate(charts)
    )
    best, second = scored[0][0], scored[1][0]
    if best > WORST_CURSOR_ERROR_PX or second < 2 * best:
        raise RuntimeError(f"No unambiguous chart: best errors {scored[:2]}")
    return charts[scored[0][1]]


def converge(frames, times, chart: Chart, unseen=False) -> tuple[float, dict]:
    """Return the chart time of the first frame and how it was found."""
    coarse, error = align(frames, times, chart)
    if unseen and error <= WORST_CURSOR_ERROR_PX:
        offset = coarse + UNSEEN_CORRECTION_MS
        return offset, {
            "chart_ms_at_first_frame": offset,
            "cursor_alignment_error_px": error,
            "coarse_to_refined_ms": UNSEEN_CORRECTION_MS,
            "approach_rings_used": 0,
        }
    # The cursor rests on finished objects, so the coarse match can be off by
    # tens of ms; approach circles must then converge on one answer.
    offset, step, rings = coarse, np.inf, 0
    for _ in range(15):
        previous = offset
        found, rings = refine_with_approach(frames, times, chart, previous)
        step = abs(found - previous)
        offset = (previous + found) / 2  # Whole steps can go back and forth.
        if step < 1:
            break
    if error > WORST_CURSOR_ERROR_PX or step >= 1 or rings < 100:
        raise RuntimeError(f"No convergence ({error=}, {step=}, {rings=})")
    return offset, {
        "chart_ms_at_first_frame": offset,
        "cursor_alignment_error_px": error,
        "coarse_to_refined_ms": offset - coarse,
        "last_refinement_step_ms": step,
        "approach_rings_used": rings,
    }


def label(name: str) -> dict:
    """Align one directory of data/captured and save where it starts."""
    frames, times = load_recording(CAPTURED / name)
    known = KNOWN.get(name)
    chart = known() if known else find_chart(frames, times)
    unseen = bool(mods_of(name) & {"HD", "FL"})
    offset, alignment = converge(frames, times, chart, unseen)
    out = LABELED / f"{name}_dense"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "kind": "auto_labels_from_chart_alignment",
        "recording": name,
        "chart": chart.name,
        "approach_rate": chart.approach_rate,
        "frames": len(frames),
        **alignment,
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2))
    return report


def recording_labels(name: str, times) -> tuple[np.ndarray, np.ndarray]:
    """Dense targets and weights for these frames of an aligned recording."""
    hidden, offset = "HD" in mods_of(name), alignment_offset(name)
    target, weight = label_recording(times, KNOWN[name](), offset, hidden)
    if was_small(CAPTURED / name):
        ignore_margin(target, weight)
    return target, weight


def alignment_offset(name: str) -> float:
    manifest = LABELED / f"{name}_dense/manifest.json"
    return json.loads(manifest.read_text())["chart_ms_at_first_frame"]
