"""Score a detector on the recorded frames training never read."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cache
from itertools import product
from pathlib import Path

from osu_vision.datasets.autolabel import hide_cursor, load_recording
from osu_vision.datasets.recordings import (
    KNOWN,
    TRAINED_SHARE,
    alignment_offset,
    mods_of,
)
from osu_vision.evaluation.replay import Truth, replay, score
from osu_vision.paths import CAPTURED
from osu_vision.perception.detector import ObjectDetector, load_detector
from osu_vision.perception.perception import FLASHLIGHT, Perception
from osu_vision.workers import worker_pool

Job = tuple[Path, str, str, bool]  # Model, device, recording, hide cursor.


@cache
def _model(path: Path, device: str) -> ObjectDetector:
    return load_detector(path, device)


def _score(job: Job) -> dict:
    path, device, name, hides = job
    frames, times = load_recording(CAPTURED / name)
    first = int(len(frames) * TRAINED_SHARE.get(name, 0))
    frames, times = frames[first:], times[first:]
    if hides:
        frames = hide_cursor(frames)
    offset = alignment_offset(name)
    truth = Truth(KNOWN[name](), offset, times[0], times[-1])
    tracking = FLASHLIGHT if "FL" in mods_of(name) else None
    perception = Perception(_model(path, device), tracking=tracking)
    played = replay(perception, frames, times)
    return {
        "recording": name,
        "cursor_hidden": hides,
        "share_trained_on": TRAINED_SHARE.get(name, 0),
        **score(played, times, truth),
    }


def score_recordings(
    path: Path, device: str, workers: int, names: Iterable[str] = KNOWN
) -> Iterator[dict]:
    """Every recording, as captured and without the Auto cursor."""
    jobs = [(path, device, *job) for job in product(names, (False, True))]
    with worker_pool(workers) as pool:
        yield from pool.map(_score, jobs)
