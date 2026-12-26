"""Train the detector on synthetic clips plus labelled Auto recordings.

Held out: the seeds of the exam, every chart that `library.json` does not list
for training, and of the recordings everything TRAINED_SHARE does not list.
The final weight average is saved without checkpoint selection.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch

from osu_vision.datasets.autolabel import hide_cursor, load_recording
from osu_vision.datasets.clips import (
    SECONDS_PER_CHART,
    WanderingCursor,
    sample_clips,
)
from osu_vision.datasets.labels import COLUMNS, ROWS
from osu_vision.datasets.library import EXAM, TRAINING, draw, entries
from osu_vision.datasets.recordings import TRAINED_SHARE, recording_labels
from osu_vision.datasets.style import PREEMPT_RANGE_MS, RADIUS_RANGE
from osu_vision.frame import (
    CHANNELS,
    HEIGHT,
    HISTORY_LAGS_MS,
    MAPS,
    WIDTH,
)
from osu_vision.paths import CAPTURED
from osu_vision.perception.detector import (
    ObjectDetector,
    Shape,
    detector_loss,
    load_detector,
    save_detector,
)
from osu_vision.perception.history import stack_history
from osu_vision.training import checkpoint
from osu_vision.training.calibration import calibrate
from osu_vision.training.loop import (
    Batch,
    Learner,
    Pace,
    StopRequest,
    batch_of,
    checkpoint_path,
    in_order,
    resume,
    run,
)
from osu_vision.workers import worker_pool

LABELLED_TOGETHER = 256  # Frames of a recording.
CHARTS_PER_CHUNK = 16  # Reading all of them would take longer than drawing.
HELD_OUT_SEED, HELD_OUT_CHUNKS = 900_000, 4
CALIBRATION_SEED, CALIBRATION_CHUNKS = 800_000, 16

Arrays = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Settings:
    chunks: int = 12000
    chunk: int = 256  # Clips drawn together by one worker.
    batch: int = 64
    real_per_batch: int = 12  # Recorded frames added to every batch.
    workers: int = 18
    learning_rate: float = 3e-3
    start_from: str = ""  # A trained model to improve, or a fresh start.
    save_every_s: float = 60.0
    report_every: int = 100
    device: str = "cuda"
    shape: Shape = field(default_factory=Shape)


def render_chunk(job: tuple[str, int, int]) -> Arrays:
    part, count, seed = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    clips = sample_clips(draw(part, CHARTS_PER_CHUNK, rng), count, rng)
    arrays = _room_for(count, 3 * len(HISTORY_LAGS_MS))
    for place, clip in enumerate(clips):
        labels = clip.labels
        parts = clip.pixels, labels.target, labels.weight
        for array, value in zip(arrays, parts, strict=True):
            array[place] = value
    return arrays


def _room_for(count: int, channels: int) -> Arrays:
    """Pictures, targets and weights, in as few bytes as they need."""
    return (
        np.empty((count, HEIGHT, WIDTH, channels), np.uint8),
        np.empty((count, CHANNELS, ROWS, COLUMNS), np.float16),
        np.empty((count, MAPS.stop, ROWS, COLUMNS), np.uint8),
    )


def real_frames(shape: Shape) -> Arrays:
    """The recorded frames training may read, with their past."""
    chosen = []
    for name, share in TRAINED_SHARE.items():
        frames, times = load_recording(CAPTURED / name)
        count = int(len(frames) * share)
        chosen.append((name, frames[:count].copy(), times[:count]))
    total = sum(len(times) for *_, times in chosen)
    arrays, first = _room_for(total, 3 * len(shape.lags_ms)), 0
    for name, frames, times in chosen:
        place = slice(first, first + len(times))
        first = place.stop
        arrays[0][place] = stack_history(frames, times, shape.lags_ms)
        # The labels of a whole recording at once would take gigabytes.
        for start in range(0, len(times), LABELLED_TOGETHER):
            part = slice(start, start + LABELLED_TOGETHER)
            labels = recording_labels(name, times[part])
            for array, values in zip(arrays[1:], labels, strict=True):
                array[place][part] = values
    return arrays


def distract(pixels: np.ndarray, rng: np.random.Generator) -> None:
    """Keep the network from reading the answer off the Auto cursor.

    Three of four clips lose it, and half get another one, anywhere.
    """
    for clip in (pixels[first::4] for first in range(3)):
        for start in range(0, pixels.shape[3], 3):
            shown = clip[..., start : start + 3]
            shown[:] = hide_cursor(np.ascontiguousarray(shown))
    for clip in pixels[::2]:
        cursor = WanderingCursor(rng, np.empty((0, 2)))
        for start in range(0, clip.shape[2], 3):
            frame = clip[:, :, start : start + 3].copy()
            cursor.draw(frame, 33.0 * start / 3)
            clip[:, :, start : start + 3] = frame


class Trainer(Learner):
    """The learner of the detector."""

    def __init__(self, settings: Settings):
        torch.manual_seed(7)
        self.shape, self.chosen = settings.shape, settings
        model = ObjectDetector(settings.shape).to(settings.device)
        if settings.start_from:
            known = load_detector(settings.start_from, settings.device)
            model.load_state_dict(known.state_dict())
        super().__init__(
            model,
            detector_loss,
            settings.chunks * (settings.chunk // settings.batch),
            settings.learning_rate,
            _comparable(settings),
        )

    def trained(self) -> ObjectDetector:
        """The averaged weights, which are steadier than the newest ones."""
        network = ObjectDetector(self.shape)
        network.load_state_dict(self.average.module.state_dict())
        return network

    def examine(self, arrays: Arrays) -> dict:
        """The loss on clips that training never sees."""
        pixels, *truth = arrays
        channels = 3 * len(self.shape.lags_ms)
        losses = [
            detector_loss(*answer)
            for answer in self.answers((pixels[..., :channels], *truth))
        ]
        return {"held_out": round(float(torch.stack(losses).mean()), 4)}


def mix(number: int, fresh: Arrays, real: Arrays, settings) -> list[Batch]:
    """Shuffle one chunk into batches; its number seeds everything random."""
    rng = np.random.default_rng((5, number))
    channels = 3 * len(settings.shape.lags_ms)
    order, batches = rng.permutation(len(fresh[0])), []
    for start in range(0, len(order), settings.batch):
        index = order[start : start + settings.batch]
        old = rng.integers(len(real[0]), size=settings.real_per_batch)
        recorded = real[0][old]
        distract(recorded, rng)
        batches.append(
            batch_of(
                np.concatenate([fresh[0][index][..., :channels], recorded]),
                np.concatenate([fresh[1][index], real[1][old]]),
                np.concatenate([fresh[2][index], real[2][old]]),
            )
        )
    return batches


def batches_of(
    trainer: Trainer, chunks: Iterator[Arrays], real: Arrays
) -> Iterator[list[Batch]]:
    for number, fresh in enumerate(chunks, trainer.done):
        yield mix(number, fresh, real, trainer.chosen)


def _comparable(settings: Settings) -> dict:
    """Settings that must not change when a run continues."""
    values = asdict(settings)
    for name in ("workers", "save_every_s", "report_every", "device"):
        del values[name]
    return values


def train(output: Path, settings: Settings) -> bool:
    """Train, or continue the interrupted run of the same name."""
    path, stop = checkpoint_path(output), StopRequest()
    trainer = Trainer(settings)
    resume(trainer, path, settings.chunks)
    with worker_pool(settings.workers) as pool:
        held = pool.map(
            render_chunk,
            [
                (EXAM, settings.chunk, HELD_OUT_SEED + i)
                for i in range(HELD_OUT_CHUNKS)
            ],
        )
        jobs = (
            (TRAINING, settings.chunk, 1000 + number)
            for number in range(trainer.done, settings.chunks)
        )
        chunks = in_order(pool, render_chunk, jobs, settings.workers)
        pixels, target, weight = map(np.concatenate, zip(*held, strict=True))
        finished = run(
            trainer,
            batches_of(trainer, chunks, real_frames(settings.shape)),
            partial(trainer.examine, (pixels, target, weight)),
            Pace(
                settings.chunks, settings.save_every_s, settings.report_every
            ),
            lambda: checkpoint.save(path, trainer.state()),
            lambda: stop.asked,
        )
        if not finished:
            pool.shutdown(cancel_futures=True)
            print(f"Stopped at chunk {trainer.done}; run again to continue")
            return False
        network = trainer.trained()
        fresh = pool.map(render_chunk, calibration_jobs(settings.chunk))
        arrays = tuple(map(np.concatenate, zip(*fresh, strict=True)))
        calibrate(network, arrays, settings.device)
    save_detector(output, network)
    write_report(output, "detector", trainer)
    checkpoint.remove(path)
    return True


def calibration_jobs(clips: int) -> list[tuple[str, int, int]]:
    """Pictures of the training charts at moments no chunk has shown."""
    return [
        (TRAINING, clips, CALIBRATION_SEED + i)
        for i in range(CALIBRATION_CHUNKS)
    ]


def write_report(output: Path, network: str, trainer: Learner) -> None:
    """Say next to a finished network how it came about."""
    report = {
        "kind": f"synthetic_clips_plus_auto_recording_{network}",
        "settings": trainer.settings,
        "seconds_per_chart": SECONDS_PER_CHART,
        "preempt_range_ms": PREEMPT_RANGE_MS,
        "radius_range_osu_px": RADIUS_RANGE,
        "training_charts": [entry.map for entry in entries(TRAINING)],
        "recording_share_trained": TRAINED_SHARE,
        "history": trainer.history,
        "elapsed_s": trainer.elapsed_s,
        "limits": "Offline training; no gameplay demonstrated.",
    }
    text = json.dumps(report, indent=2)
    output.with_suffix(".training.json").write_text(text)
