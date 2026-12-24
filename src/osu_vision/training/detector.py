"""Train the detector on synthetic clips plus labelled Auto recordings.

The run is a fixed sequence of chunks, each drawn from its own seed, so it can
stop at any time and continue exactly where the last checkpoint left it.

Held out: the seeds of the exam, the charts of the 39804 beatmap set, and of
the recordings everything TRAINED_SHARE does not list. The final weight
average is saved without checkpoint selection.
"""

from __future__ import annotations

import json
import signal
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.optim import swa_utils

from osu_vision.datasets.autolabel import hide_cursor, load_recording
from osu_vision.datasets.beatmap import load_archive
from osu_vision.datasets.clips import (
    SECONDS_PER_CHART,
    WanderingCursor,
    sample_clips,
)
from osu_vision.datasets.recordings import TRAINED_SHARE, recording_labels
from osu_vision.datasets.style import PREEMPT_RANGE_MS, RADIUS_RANGE
from osu_vision.paths import BEATMAPS, CAPTURED, CHECKPOINTS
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
from osu_vision.workers import worker_pool

TRAIN_SETS, HELD_OUT_SETS = ("163112", "859783"), ("39804",)
HELD_OUT_SEED, HELD_OUT_CHUNKS = 900_000, 4
CALIBRATION_SEED, CALIBRATION_CHUNKS = 800_000, 16

Arrays = tuple[np.ndarray, np.ndarray, np.ndarray]
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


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


def render_chunk(job: tuple[tuple[str, ...], int, int]) -> Arrays:
    sets, count, seed = job
    cv2.setNumThreads(1)
    charts = [c for s in sets for c in load_archive(BEATMAPS / f"{s}.osz")]
    clips = sample_clips(charts, count, np.random.default_rng(seed))
    return (
        np.stack([clip.pixels for clip in clips]),
        np.stack([clip.labels.target for clip in clips]).astype(np.float16),
        np.stack([clip.labels.weight for clip in clips]).astype(np.uint8),
    )


def real_frames(shape: Shape) -> Arrays:
    """The recorded frames training may read, with their past."""
    parts = []
    for name, share in TRAINED_SHARE.items():
        frames, times = load_recording(CAPTURED / name)
        count = int(len(frames) * share)
        pixels = stack_history(frames[:count], times[:count], shape.lags_ms)
        parts.append((pixels, *recording_labels(name, times[:count])))
    pixels, target, weight = map(np.concatenate, zip(*parts, strict=True))
    return pixels, target, weight


def distract(pixels: np.ndarray, rng: np.random.Generator) -> None:
    """Keep the network from reading the answer off the Auto cursor.

    Half of the clips lose it, and half get a second one, anywhere.
    """
    for clip in pixels[::4], pixels[1::4]:
        for start in range(0, pixels.shape[3], 3):
            shown = clip[..., start : start + 3]
            shown[:] = hide_cursor(np.ascontiguousarray(shown))
    for clip in pixels[::2]:
        cursor = WanderingCursor(rng, np.empty((0, 2)))
        for start in range(0, clip.shape[2], 3):
            frame = clip[:, :, start : start + 3].copy()
            cursor.draw(frame, 33.0 * start / 3)
            clip[:, :, start : start + 3] = frame


class Trainer:
    """The network and everything a checkpoint has to restore."""

    def __init__(self, settings: Settings):
        torch.manual_seed(7)
        self.settings, device = settings, settings.device
        self.model = ObjectDetector(settings.shape).to(device)
        if settings.start_from:
            known = load_detector(settings.start_from, device)
            self.model.load_state_dict(known.state_dict())
        self.average = swa_utils.AveragedModel(
            self.model,
            multi_avg_fn=swa_utils.get_ema_multi_avg_fn(0.998),
            use_buffers=True,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=settings.learning_rate,
            weight_decay=1e-3,
        )
        self.schedule = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            settings.learning_rate,
            total_steps=settings.chunks * (settings.chunk // settings.batch),
            pct_start=0.1,
        )
        self.scaler = torch.amp.GradScaler(
            init_scale=2.0**11, enabled=device == "cuda"
        )
        self.done = 0  # Chunks learned so far.
        self.elapsed_s = 0.0
        self.history: list[dict] = []

    def _parts(self) -> dict:
        return {
            "model": self.model,
            "average": self.average,
            "optimizer": self.optimizer,
            "schedule": self.schedule,
            "scaler": self.scaler,
        }

    def state(self) -> dict:
        return {
            **{
                name: part.state_dict() for name, part in self._parts().items()
            },
            "done": self.done,
            "elapsed_s": self.elapsed_s,
            "history": self.history,
            "settings": _comparable(self.settings),
        }

    def restore(self, state: dict) -> None:
        if state["settings"] != _comparable(self.settings):
            raise ValueError(
                "The checkpoint was made with other settings: "
                f"{state['settings']}"
            )
        for name, part in self._parts().items():
            part.load_state_dict(state[name])
        self.done, self.history = state["done"], state["history"]
        self.elapsed_s = state["elapsed_s"]

    def learn_chunk(self, batches: list[Batch]) -> float:
        """One pass over a prepared chunk."""
        self.model.train()
        noise = torch.Generator(self.settings.device).manual_seed(self.done)
        losses = [self._step(*self._inputs(b), noise) for b in batches]
        self.done += 1
        return float(np.mean(losses))

    def _inputs(self, batch: Batch) -> Batch:
        image, target, weight = (
            part.to(self.settings.device, non_blocking=True) for part in batch
        )
        pixels = image.permute(0, 3, 1, 2).float() / 255
        return pixels, target.float(), weight.float()

    def _step(self, x, target, weight, noise) -> float:
        # One colour gain per clip: its frames share the same screen.
        gain = torch.empty(len(x), 3, 1, 1, device=x.device)
        gain = gain.uniform_(0.75, 1.2, generator=noise)
        gain = gain.repeat(1, x.shape[1] // 3, 1, 1)
        grain = torch.empty_like(x).normal_(0, 0.012, generator=noise)
        x = (x * gain + grain).clamp(0, 1)
        with torch.autocast(
            x.device.type, torch.float16, enabled=self.scaler.is_enabled()
        ):
            output = self.model(x)
        loss = detector_loss(output.float(), target, weight)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.schedule.step()
        self.average.update_parameters(self.model)
        return loss.item()

    def trained(self) -> ObjectDetector:
        """The averaged weights, which are steadier than the newest ones."""
        network = ObjectDetector(self.settings.shape)
        network.load_state_dict(self.average.module.state_dict())
        return network

    def held_out_loss(self, arrays: Arrays) -> float:
        self.average.eval()
        channels = 3 * len(self.settings.shape.lags_ms)
        losses = []
        with torch.inference_mode():
            for start in range(0, len(arrays[0]), 64):
                part = slice(start, start + 64)
                pixels = arrays[0][part][..., :channels]
                x, target, weight = self._inputs(
                    _batch(pixels, arrays[1][part], arrays[2][part])
                )
                losses.append(detector_loss(self.average(x), target, weight))
        return float(torch.stack(losses).mean())


def _batch(*arrays: np.ndarray) -> Batch:
    image, target, weight = map(torch.from_numpy, arrays)
    if not torch.cuda.is_available():
        return image, target, weight
    return image.pin_memory(), target.pin_memory(), weight.pin_memory()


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
            _batch(
                np.concatenate([fresh[0][index][..., :channels], recorded]),
                np.concatenate([fresh[1][index], real[1][old]]),
                np.concatenate([fresh[2][index], real[2][old]]),
            )
        )
    return batches


def _ahead(items: Iterator[list[Batch]]) -> Iterator[list[Batch]]:
    """Prepare the next item in a thread while the current one is used."""
    with ThreadPoolExecutor(1) as thread:
        job = thread.submit(next, items, None)
        while (item := job.result()) is not None:
            job = thread.submit(next, items, None)
            yield item


def _comparable(settings: Settings) -> dict:
    """Settings that must not change when a run continues."""
    values = asdict(settings)
    for name in ("workers", "save_every_s", "report_every", "device"):
        del values[name]
    return values


def chunk_stream(pool, settings: Settings, first: int) -> Iterator[Arrays]:
    """Fresh chunks in order, a few prepared ahead of time."""
    waiting: deque = deque()
    for number in range(first, settings.chunks):
        job = (TRAIN_SETS, settings.chunk, 1000 + number)
        waiting.append(pool.submit(render_chunk, job))
        if len(waiting) > settings.workers + 2:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


class _StopRequest:
    """Turn Ctrl+C or a shutdown signal into a clean save and exit."""

    def __init__(self):
        self.asked = False
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, self._ask)

    def _ask(self, *_):
        self.asked = True


def run(
    trainer: Trainer,
    chunks: Iterator[Arrays],
    real: Arrays,
    held: Arrays,
    save: Callable[[], None],
    stopped: Callable[[], bool] = lambda: False,
) -> bool:
    """Learn until the end, or return False when asked to stop early."""
    settings = trainer.settings
    before = trainer.elapsed_s
    started = saved = time.perf_counter()
    losses = []
    prepared = (
        mix(number, fresh, real, settings)
        for number, fresh in enumerate(chunks, trainer.done)
    )
    for batches in _ahead(prepared):
        losses.append(trainer.learn_chunk(batches))
        now = time.perf_counter()
        trainer.elapsed_s = before + now - started
        last = trainer.done == settings.chunks
        if trainer.done % settings.report_every == 0 or last:
            entry = {
                "chunk": trainer.done,
                "loss": round(float(np.mean(losses)), 4),
                "held_out": round(trainer.held_out_loss(held), 4),
            }
            trainer.history.append(entry)
            print(json.dumps(entry), f"{trainer.elapsed_s:.0f}s", flush=True)
            losses = []
        if stopped():
            save()
            return False
        if now - saved > settings.save_every_s:
            save()
            saved = time.perf_counter()
    return True


def checkpoint_path(output: Path) -> Path:
    return CHECKPOINTS / f"{output.stem}.ckpt"


def train(output: Path, settings: Settings) -> bool:
    """Train, or continue the interrupted run of the same name."""
    path, stop = checkpoint_path(output), _StopRequest()
    trainer = Trainer(settings)
    state = checkpoint.load(path)
    if state is not None:
        trainer.restore(state)
        print(f"Continuing at chunk {trainer.done}/{settings.chunks}")
    with worker_pool(settings.workers) as pool:
        held = pool.map(
            render_chunk,
            [
                (HELD_OUT_SETS, settings.chunk, HELD_OUT_SEED + i)
                for i in range(HELD_OUT_CHUNKS)
            ],
        )
        chunks = chunk_stream(pool, settings, trainer.done)
        pixels, target, weight = map(np.concatenate, zip(*held, strict=True))
        finished = run(
            trainer,
            chunks,
            real_frames(settings.shape),
            (pixels, target, weight),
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
    write_report(output, trainer)
    checkpoint.remove(path)
    return True


def calibration_jobs(clips: int) -> list[tuple[tuple[str, ...], int, int]]:
    """Pictures of the training charts at moments no chunk has shown."""
    return [
        (TRAIN_SETS, clips, CALIBRATION_SEED + i)
        for i in range(CALIBRATION_CHUNKS)
    ]


def write_report(output: Path, trainer: Trainer) -> None:
    report = {
        "kind": "synthetic_clips_plus_auto_recording_detector",
        "settings": _comparable(trainer.settings),
        "seconds_per_chart": SECONDS_PER_CHART,
        "preempt_range_ms": PREEMPT_RANGE_MS,
        "radius_range_osu_px": RADIUS_RANGE,
        "train_sets": TRAIN_SETS,
        "held_out_sets": HELD_OUT_SETS,
        "recording_share_trained": TRAINED_SHARE,
        "history": trainer.history,
        "elapsed_s": trainer.elapsed_s,
        "limits": "Offline training; no gameplay demonstrated.",
    }
    text = json.dumps(report, indent=2)
    output.with_suffix(".training.json").write_text(text)
