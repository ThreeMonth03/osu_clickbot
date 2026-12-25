"""The small network behind `rings`: unrolled pictures -> odds of lines."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from osu_vision.frame import HISTORY_LAGS_MS
from osu_vision.perception.detector import load_network
from osu_vision.perception.perception import Eyes
from osu_vision.perception.reading import BIAS_KNOTS
from osu_vision.perception.rings import RADII

TASK = "ring_reader_v3"
WIDTH, LINES = 32, 3  # The lines are RING, EDGE and FADED.
COARSE = 4  # Neighbouring radii that the view of the whole takes together.


def _halved(inputs, outputs):
    """Look around in both directions and keep every other angle."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, (5, 3), (2, 1), (2, 1), bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


def _along(inputs, outputs, reach):
    return nn.Sequential(
        nn.Conv1d(inputs, outputs, reach, 1, reach // 2, bias=False),
        nn.BatchNorm1d(outputs),
        nn.ReLU(inplace=True),
    )


class RingNetwork(nn.Module):
    faded_bias: torch.Tensor  # Measured after training.

    def __init__(self):
        super().__init__()
        self.register_buffer("faded_bias", torch.zeros(len(BIAS_KNOTS)))
        self.around = nn.Sequential(
            _halved(3 * len(HISTORY_LAGS_MS), WIDTH),
            _halved(WIDTH, WIDTH),
            _halved(WIDTH, 2 * WIDTH),
            _halved(2 * WIDTH, 2 * WIDTH),
        )
        self.outwards = nn.Sequential(
            _along(6 * WIDTH, 3 * WIDTH, 5),
            _along(3 * WIDTH, 3 * WIDTH, 9),
        )
        self.lines = nn.Conv1d(3 * WIDTH, LINES, 5, 1, 2)
        # Start from "no line here", since almost every radius is empty.
        nn.init.constant_(self.lines.get_parameter("bias"), -4.0)
        # How far a note has faded shows near it, not where a ring would be.
        self.whole = nn.Sequential(
            nn.Conv1d(3 * WIDTH, 48, 1),
            nn.ReLU(inplace=True),
            nn.AvgPool1d(COARSE),
            nn.Flatten(),
            nn.Linear(48 * (RADII // COARSE), 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, RADII),
        )

    def forward(self, x):
        x = self.around(x)
        # A ring is there from every angle: its faintest part counts too.
        x = torch.cat([x.mean(2), x.amax(2), x.amin(2)], 1)
        x = self.outwards(x)
        rings, faded = self.lines(x).split((LINES - 1, 1), 1)
        return torch.cat([rings, faded + self.whole(x)[:, None]], 1)


def save_rings(path, model: RingNetwork) -> None:
    torch.save({"model": model.state_dict(), "task": TASK}, path)


def load_rings(path, device) -> RingNetwork:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("task") != TASK:
        raise ValueError(f"{path} is not a {TASK} checkpoint")
    model = RingNetwork().to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


class TorchRings:
    """A trained network as the reader that live code calls."""

    def __init__(self, model: RingNetwork, device):
        self._model, self._device = model.to(device).eval(), device
        self.faded_bias = model.faded_bias.cpu().numpy()

    def __call__(self, pictures: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(pictures).to(self._device).permute(0, 3, 1, 2)
        with torch.inference_mode():
            return self._model(x.float() / 255).cpu().numpy()


def load_eyes(detector, rings, device) -> Eyes:
    """Both networks from their checkpoints; `rings` may be None."""
    reader = TorchRings(load_rings(rings, device), device) if rings else None
    return Eyes(load_network(detector, device), reader)
