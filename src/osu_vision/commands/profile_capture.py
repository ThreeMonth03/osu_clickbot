"""Bounded, observation-only capture profiling for the isolated client.

No pixels are saved and no input is applied. All timestamps use Windows QPC.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from osu_vision.capture.profiler import CaptureProfiler
from osu_vision.capture.reader import LatestFrame
from osu_vision.capture.target import Target, find_target
from osu_vision.commands.capture import open_camera
from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.stats import percentiles

SIZES = {"playfield": None, "small": (256, 192), "fixed": (1024, 768)}
NOTE = (
    "Windows QPC only. Producer means acquired DXGI frames, not game render "
    "FPS. No input applied."
)


def parse(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py profile-capture", description=__doc__
    )
    parser.add_argument(
        "--mode", choices=("threaded", "grab"), default="threaded"
    )
    parser.add_argument("--backend", choices=("dxgi", "winrt"), default="dxgi")
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--fps", type=int, default=120)
    parser.add_argument("--switch-ms", type=float, default=5)
    parser.add_argument("--size", choices=tuple(SIZES), default="playfield")
    parser.add_argument("--late-release", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    if (
        not 0 < args.seconds <= 60
        or not 1 <= args.fps <= 360
        or not 0.1 <= args.switch_ms <= 5
    ):
        parser.error("Invalid bounded diagnostic settings")
    if args.output.exists():
        parser.error("Diagnostic output already exists")
    return args


class ThreadedSource:
    """Frames from DXcam's own thread, as the normal session reads them."""

    def __init__(self, camera, target: Target, fps: int):
        self.read: list[tuple[float, int]] = []
        self._reader = LatestFrame(
            camera, lambda stamp, at_ns: self.read.append((stamp, at_ns))
        )
        camera.start(
            region=target.output_region, target_fps=fps, video_mode=False
        )
        self._reader.start()

    def next(self, stamp):
        return self._reader.newer_than(stamp)

    def close(self):
        self._reader.ask_to_stop()


class GrabSource:
    """Frames grabbed on this thread at a fixed pace."""

    def __init__(self, camera, target: Target, fps: int):
        self.read: list[tuple[float, int]] = []
        self._camera, self._target, self._fps = camera, target, fps
        self._next_tick = time.perf_counter()

    def next(self, stamp):
        wait = self._next_tick - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        self._next_tick = max(
            self._next_tick + 1 / self._fps, time.perf_counter()
        )
        frame = self._camera.grab(region=self._target.output_region)
        taken = self._camera._duplicator.latest_frame_time
        return None if frame is None or taken == stamp else (frame, taken)

    def close(self):
        """Nothing runs in the background."""


class Consumer:
    """Do the work of a session without a policy and time each stage."""

    def __init__(self, target: Target, profiler: CaptureProfiler):
        self.target, self.profiler = target, profiler
        self.consumed: list[tuple[float, int]] = []
        self.identical_pixels = 0
        self._stamp: float | None = None
        self._pixels: np.ndarray | None = None

    def run(self, source: ThreadedSource | GrabSource, seconds: float) -> str:
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            guard_start = time.perf_counter_ns()
            problem = self.target.problem()
            self.profiler.events.append(
                ("window_guard", guard_start, time.perf_counter_ns())
            )
            problem = problem or self._step(source)
            if problem:
                return problem
        return "duration"

    def _step(self, source) -> str | None:
        pair = source.next(self._stamp)
        if pair is None:
            time.sleep(0.0005)
            return None
        frame, stamp = pair
        begin = time.perf_counter_ns()
        resized = cv2.resize(
            frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
        )
        if problem := self.target.problem():
            return problem
        if self._pixels is not None:
            self.identical_pixels += np.array_equal(resized, self._pixels)
        self._pixels, self._stamp = resized, stamp
        end = time.perf_counter_ns()
        self.consumed.append((stamp, end))
        self.profiler.events.append(("consumer_preprocess", begin, end))
        return None


def summarise(profiler, consumer: Consumer, elapsed: float) -> dict:
    stages = defaultdict(list)
    for name, begin, end in profiler.events:
        stages[name].append((end - begin) / 1e6)
    acquired, consumed = profiler.produced, consumer.consumed
    return {
        "elapsed_s": elapsed,
        "produced_frames": len(acquired),
        "produced_fps": len(acquired) / elapsed,
        "consumed_frames": len(consumed),
        "consumed_fps": len(consumed) / elapsed,
        "identical_pixel_frames": consumer.identical_pixels,
        "accumulated_desktop_frames": sum(row[2] for row in acquired),
        "source_interval_ms": percentiles(
            np.diff([row[0] for row in acquired]) * 1000
        ),
        "capture_age_ms": percentiles(
            [(end / 1e9 - stamp) * 1000 for stamp, end in consumed]
        ),
        "stages_ms": {
            name: {"count": len(values), **percentiles(values)}
            for name, values in stages.items()
        },
        "note": NOTE,
    }


def main(arguments: list[str]) -> None:
    args = parse(arguments)
    cv2.setNumThreads(1)
    sys.setswitchinterval(args.switch_ms / 1000)
    target = find_target(size=SIZES[args.size])
    target.wait_for_foreground(0)
    camera = open_camera(target, backend=args.backend)
    camera._duplicator.early_release_frame = not args.late_release
    profiler = CaptureProfiler(camera)
    profiler.install()
    consumer = Consumer(target, profiler)
    kind = ThreadedSource if args.mode == "threaded" else GrabSource
    start = time.perf_counter()
    try:
        source = kind(camera, target, args.fps)
        try:
            stop_reason = consumer.run(source, args.seconds)
        finally:
            elapsed = time.perf_counter() - start
            source.close()
    finally:
        camera.stop()
        profiler.restore()
        camera.release()
    result = {
        "config": {**vars(args), "output": str(args.output)},
        **target.as_dict(),
        "stop_reason": stop_reason,
        "read_frames": len(source.read),
        **summarise(profiler, consumer, elapsed),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    events = {
        "stages": profiler.events,
        "acquired": profiler.produced,
        "read": source.read,
        "consumed": consumer.consumed,
    }
    args.output.with_suffix(".events.json").write_text(
        json.dumps(events), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
