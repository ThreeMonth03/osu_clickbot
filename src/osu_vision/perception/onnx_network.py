"""Run an exported network with ONNX Runtime, for a computer without PyTorch.

The `export` command writes two files per network: the network itself, and the
few facts that a checkpoint also remembers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime  # pyright: ignore[reportMissingImports] - Windows only

from osu_vision.frame import HEIGHT, HISTORY_LAGS_MS, WIDTH
from osu_vision.perception.perception import Eyes
from osu_vision.perception.rings import ANGLES, RADII

THREADS = 8  # More make single frames later, not faster.
# DirectML uses any graphics card, from any maker.
GRAPHICS_CARD, PROCESSOR = "DmlExecutionProvider", "CPUExecutionProvider"
TRIALS = 20
# Crowded places in one picture of a hard map: usually, and nearly always.
USUAL_PLACES, MOST_PLACES = 2, 8


class _Session:
    """Pictures as bytes, with the channels last, in; its answers out."""

    def __init__(self, path: Path, provider: str, at_once: int | None):
        self.on_graphics_card = provider == GRAPHICS_CARD
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        # A graphics card prepares itself for each new number of pictures,
        # which takes longer than the answer. So it always gets the same one.
        self._at_once = at_once if self.on_graphics_card else None
        if self._at_once:
            options.add_free_dimension_override_by_name(
                "places", self._at_once
            )
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=[provider]
        )
        self._input = self._session.get_inputs()[0].name

    def _run(self, pictures: np.ndarray) -> np.ndarray:
        return self._session.run(None, {self._input: pictures})[0]

    def __call__(self, pictures: np.ndarray) -> np.ndarray:
        size = self._at_once
        if not size:
            return self._run(pictures)
        full = np.zeros(
            (-(-len(pictures) // size) * size, *pictures.shape[1:]),
            pictures.dtype,
        )
        full[: len(pictures)] = pictures
        parts = [
            self._run(full[first : first + size])
            for first in range(0, len(full), size)
        ]
        return np.concatenate(parts)[: len(pictures)]

    def usual_ms(self, pictures: np.ndarray) -> float:
        took_ms = []
        for _ in range(TRIALS):
            started = time.perf_counter_ns()
            self(pictures)
            took_ms.append((time.perf_counter_ns() - started) / 1e6)
        return float(np.median(took_ms))


def _quickest(
    path: Path, example: tuple[int, ...], at_once: int | None = None
) -> _Session:
    """On the graphics card or the processor, whichever is quicker here.

    Not every computer has a graphics card that beats its processor, and some
    have a driver that fails.
    """
    pictures = np.zeros(example, np.uint8)
    sessions = [_Session(path, PROCESSOR, at_once)]
    if GRAPHICS_CARD in onnxruntime.get_available_providers():
        try:
            session = _Session(path, GRAPHICS_CARD, at_once)
            session(pictures)
            sessions.append(session)
        except Exception:  # noqa: BLE001 - Its errors share no type.
            pass  # The processor can do it, and the caller tells which did.
    return min(sessions, key=lambda session: session.usual_ms(pictures))


class OnnxNetwork:
    def __init__(self, path: Path):
        facts = json.loads(path.with_suffix(".json").read_text())
        self.lags_ms: tuple[float, ...] = tuple(facts["lags_ms"])
        self.approach_bias = np.array(facts["approach_bias"])
        channels = 3 * len(self.lags_ms)
        self._answer = _quickest(path, (1, HEIGHT, WIDTH, channels))
        self.on_graphics_card = self._answer.on_graphics_card

    def __call__(self, pixels: np.ndarray) -> np.ndarray:
        return self._answer(pixels[None])[0]


class OnnxRings:
    def __init__(self, path: Path):
        facts = json.loads(path.with_suffix(".json").read_text())
        self.faded_bias = np.array(facts["faded_bias"])
        example = (USUAL_PLACES, ANGLES, RADII, 3 * len(HISTORY_LAGS_MS))
        self._answer = _quickest(path, example, at_once=MOST_PLACES)

    def __call__(self, pictures: np.ndarray) -> np.ndarray:
        return self._answer(pictures)


def onnx_eyes(network: Path, rings: Path) -> Eyes:
    return Eyes(OnnxNetwork(network), OnnxRings(rings))


def on_graphics_card(eyes: Eyes) -> bool:
    network = eyes.network
    return isinstance(network, OnnxNetwork) and network.on_graphics_card
