"""What every training run shares: learning, order and safe stops.

A run is a fixed sequence of chunks, each made from its own number, so it can
stop at any time and continue exactly where the last checkpoint left it.
"""

from __future__ import annotations

import json
import signal
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch
from torch import nn
from torch.optim import swa_utils

from osu_vision.paths import CHECKPOINTS
from osu_vision.training import checkpoint

Item = TypeVar("Item")
Job = TypeVar("Job")
Batch = tuple[torch.Tensor, ...]  # Pictures, then what the loss needs.


class Learner:
    """A network, its optimizer, and all that a checkpoint has to restore.

    `loss` takes the answer of the network and the rest of a batch, whose
    first part is always pictures, as bytes with the channels last.
    """

    def __init__(
        self,
        model: nn.Module,
        loss: Callable[..., torch.Tensor],
        steps: int,
        learning_rate: float,
        settings: dict,
    ):
        self.model, self._loss, self.settings = model, loss, settings
        self.device = next(model.parameters()).device
        self.average = swa_utils.AveragedModel(
            model,
            multi_avg_fn=swa_utils.get_ema_multi_avg_fn(0.998),
            use_buffers=True,
        )
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=1e-3
        )
        self.schedule = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, learning_rate, total_steps=steps, pct_start=0.1
        )
        self.scaler = torch.amp.GradScaler(
            init_scale=2.0**11, enabled=self.device.type == "cuda"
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
            "settings": self.settings,
        }

    def restore(self, state: dict) -> None:
        if state["settings"] != self.settings:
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
        noise = torch.Generator(self.device).manual_seed(self.done)
        losses = [self._step(*self.inputs(b), noise=noise) for b in batches]
        self.done += 1
        return float(np.mean(losses))

    def inputs(self, batch: Batch) -> Batch:
        pictures, *truth = (
            part.to(self.device, non_blocking=True) for part in batch
        )
        pixels = pictures.permute(0, 3, 1, 2).float() / 255
        return pixels, *(part.float() for part in truth)

    def _step(self, x, *truth, noise) -> float:
        # One colour gain per picture: its frames share the same screen.
        gain = torch.empty(len(x), 3, 1, 1, device=x.device)
        gain = gain.uniform_(0.75, 1.2, generator=noise)
        gain = gain.repeat(1, x.shape[1] // 3, 1, 1)
        grain = torch.empty_like(x).normal_(0, 0.012, generator=noise)
        x = (x * gain + grain).clamp(0, 1)
        with torch.autocast(
            x.device.type, torch.float16, enabled=self.scaler.is_enabled()
        ):
            output = self.model(x)
        loss = self._loss(output.float(), *truth)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.schedule.step()
        self.average.update_parameters(self.model)
        return loss.item()

    def answers(self, arrays, size: int = 64) -> Iterator[tuple]:
        """What the averaged network says to finished arrays, in parts."""
        self.average.eval()
        with torch.inference_mode():
            for start in range(0, len(arrays[0]), size):
                part = slice(start, start + size)
                x, *truth = self.inputs(batch_of(*(a[part] for a in arrays)))
                yield self.average(x), *truth


def batch_of(*arrays: np.ndarray) -> Batch:
    parts = tuple(map(torch.from_numpy, arrays))
    if not torch.cuda.is_available():
        return parts
    return tuple(part.pin_memory() for part in parts)


@dataclass(frozen=True)
class Pace:
    chunks: int
    save_every_s: float = 60.0
    report_every: int = 100


class StopRequest:
    """Turn Ctrl+C or a shutdown signal into a clean save and exit."""

    def __init__(self):
        self.asked = False
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, self._ask)

    def _ask(self, *_):
        self.asked = True


def in_order(
    pool, work: Callable[[Job], Item], jobs: Iterable[Job], waiting_most: int
) -> Iterator[Item]:
    """Results in the order of the jobs, a few prepared ahead of time."""
    waiting: deque = deque()
    for job in jobs:
        waiting.append(pool.submit(work, job))
        if len(waiting) > waiting_most:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


def ahead(items: Iterator[Item]) -> Iterator[Item]:
    """Prepare the next item in a thread while the current one is used."""
    with ThreadPoolExecutor(1) as thread:
        job = thread.submit(next, items, None)
        while (item := job.result()) is not None:
            job = thread.submit(next, items, None)
            yield item


def run(
    learner: Learner,
    prepared: Iterator[list],
    examine: Callable[[], dict],
    pace: Pace,
    save: Callable[[], None],
    stopped: Callable[[], bool] = lambda: False,
) -> bool:
    """Learn until the end, or return False when asked to stop early."""
    before = learner.elapsed_s
    started = saved = time.perf_counter()
    losses = []
    for batches in ahead(prepared):
        losses.append(learner.learn_chunk(batches))
        now = time.perf_counter()
        learner.elapsed_s = before + now - started
        last = learner.done == pace.chunks
        if learner.done % pace.report_every == 0 or last:
            entry = {
                "chunk": learner.done,
                "loss": round(float(np.mean(losses)), 4),
                **examine(),
            }
            learner.history.append(entry)
            print(json.dumps(entry), f"{learner.elapsed_s:.0f}s", flush=True)
            losses = []
        if stopped():
            save()
            return False
        if now - saved > pace.save_every_s:
            save()
            saved = time.perf_counter()
    return True


def checkpoint_path(output: Path) -> Path:
    return CHECKPOINTS / f"{output.stem}.ckpt"


def resume(learner: Learner, path: Path, chunks: int) -> None:
    """Pick up an interrupted run, if there is one."""
    state = checkpoint.load(path)
    if state is not None:
        learner.restore(state)
        print(f"Continuing at chunk {learner.done}/{chunks}")
