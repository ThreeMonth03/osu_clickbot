"""Dense detector: BGR frames -> heads, approach progress, balls."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional

from osu_vision.frame import (
    APPROACH,
    BALL,
    CHANNELS,
    DOUBT,
    HEAD,
    HIDDEN,
    HISTORY_LAGS_MS,
    IS_SLIDER,
    OFFSET_X,
    SIZE,
    SIZE_UNIT_PX,
    SPIN,
    WIDTH,
)

TASK = "object_detector_v4"
FINER = 2  # Output cells per side of one stride-4 feature.
# More than dense AR0 scenes ever show; bounds the work on odd screens.
MOST_PEAKS = 32
# Approach values at which a finished network knows its typical error.
OFFSETS = -10.0, 10.0  # In cells; notes of a stack move aside.
BIAS_KNOTS = np.linspace(0.05, 0.95, 10)


@dataclass(frozen=True)
class Shape:
    """What a checkpoint must remember to rebuild its network."""

    history: bool = True  # Also look at the older HISTORY_LAGS_MS frames.
    widths: tuple[int, ...] = (32, 64, 96, 160, 256)

    @property
    def lags_ms(self) -> tuple[float, ...]:
        return HISTORY_LAGS_MS if self.history else HISTORY_LAGS_MS[:1]


def _block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class ObjectDetector(nn.Module):
    """Small U-Net; the 1/32 level sees whole approach circles (4x radius)."""

    approach_bias: torch.Tensor  # Without and with HD, at BIAS_KNOTS.

    def __init__(self, shape: Shape | None = None):
        super().__init__()
        self.shape = shape or Shape()
        table = torch.zeros(2, len(BIAS_KNOTS))
        self.register_buffer("approach_bias", table)
        widths = self.shape.widths
        previous = 3 * len(self.shape.lags_ms)
        self.down = nn.ModuleList()
        for width in widths:
            self.down.append(
                nn.Sequential(_block(previous, width, 2), _block(width, width))
            )
            previous = width
        self.up = nn.ModuleList()
        for width in reversed(widths[1:-1]):
            self.up.append(_block(previous + width, width))
            previous = width
        output = nn.Conv2d(widths[2], CHANNELS * FINER**2, 1)
        self.head = nn.Sequential(
            _block(previous, widths[2]), output, nn.PixelShuffle(FINER)
        )
        # Start from "nothing here", since almost every cell is empty.
        with torch.no_grad():
            output.get_parameter("bias")[: 3 * FINER**2] = -4.0

    def forward(self, x):
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
        for layer, skip in zip(self.up, reversed(skips[1:-1]), strict=True):
            x = functional.interpolate(x, scale_factor=2.0, mode="nearest")
            x = layer(torch.cat([x, skip], 1))
        return self.head(x)


@dataclass(frozen=True)
class Detection:
    """Pixel position in the 256x192 crop; approach runs 1 -> 0 at hit time.

    `doubt` is the error the network expects in its own approach reading.
    """

    x: float
    y: float
    score: float
    approach: float = 0.0
    is_slider: bool = False
    doubt: float = 0.02
    hidden: bool = False  # Without an approach circle, as with HD.
    radius: float = 18.0


def _peaks(
    logits: np.ndarray, threshold: float
) -> list[tuple[int, int, float]]:
    highest = cv2.dilate(logits, np.ones((3, 3), np.uint8))
    enough = np.log(threshold / (1 - threshold))
    rows, columns = np.nonzero((logits >= highest) & (logits > enough))
    values = logits[rows, columns]
    best = np.argsort(-values)[:MOST_PEAKS]
    return [
        (int(rows[i]), int(columns[i]), float(1 / (1 + np.exp(-values[i]))))
        for i in best
    ]


def decode(
    output: np.ndarray,
    threshold: float = 0.4,
    approach_bias: np.ndarray | None = None,
):
    """Turn one network output into heads, balls and a spinner flag."""
    stride = WIDTH / output.shape[-1]

    def approach_of(cell) -> float:
        reading = float(cell[APPROACH])
        if approach_bias is None:
            return reading
        table = approach_bias[int(cell[HIDDEN] > 0)]
        return reading - float(np.interp(reading, BIAS_KNOTS, table))

    def build(channel):
        found = []
        for row, column, score in _peaks(output[channel], threshold):
            cell = output[:, row, column]
            dx, dy = np.clip(cell[OFFSET_X : OFFSET_X + 2], *OFFSETS)
            found.append(
                Detection(
                    float((column + dx) * stride),
                    float((row + dy) * stride),
                    score,
                    approach_of(cell),
                    bool(cell[IS_SLIDER] > 0),
                    float(np.exp(np.clip(cell[DOUBT], -7, 0))),
                    bool(cell[HIDDEN] > 0),
                    float(cell[SIZE]) * SIZE_UNIT_PX,
                )
            )
        return found

    return build(HEAD), build(BALL), bool(_peaks(output[SPIN], 0.5))


def _heatmap_loss(logits, truth, weight, positive):
    """Focal loss that is mild near a peak."""
    probability = logits.sigmoid()
    hit = positive * (1 - probability) ** 2 * functional.logsigmoid(logits)
    empty = weight * (1 - positive) * (1 - truth) ** 4 * probability**2
    total = hit + empty * functional.logsigmoid(-logits)
    return -total.sum() / positive.sum().clamp(min=1)


def detector_loss(output, target, weight):
    """Heatmaps everywhere; the other channels only at labelled centres."""
    truth = target[:, :3]
    positive = truth.eq(1).float() * weight
    heads = positive[:, HEAD]
    head_count = heads.sum().clamp(min=1)
    located = (heads + positive[:, BALL]).clamp(max=1)
    offsets = (output[:, 3:5] - target[:, 3:5]).abs().sum(1) * located
    approach = target[:, APPROACH]
    # The readings just before the hit decide when to press.
    closeness = 1 + 2 * (1 - approach).clamp(0, 1) ** 2
    error = (output[:, APPROACH] - approach).abs()
    size = (output[:, SIZE] - target[:, SIZE]).abs()
    # Laplace likelihood: the network also learns how far off it may be.
    doubt = output[:, DOUBT].clamp(-7, 0)
    likelihood = (error * torch.exp(-doubt) + doubt) * heads
    traits = [IS_SLIDER, HIDDEN]
    trait = functional.binary_cross_entropy_with_logits(
        output[:, traits], target[:, traits], reduction="none"
    )
    return (
        _heatmap_loss(output[:, :3], truth, weight, positive)
        + offsets.sum() / located.sum().clamp(min=1)
        + 8 * (error * closeness * heads).sum() / head_count
        + 0.2 * likelihood.sum() / head_count
        + 2 * (size * heads).sum() / head_count
        + 0.3 * (trait.sum(1) * heads).sum() / head_count
    )


def save_detector(path, model: ObjectDetector) -> None:
    content = {
        "model": model.state_dict(),
        "shape": asdict(model.shape),
        "task": TASK,
    }
    torch.save(content, path)


def load_detector(path, device) -> ObjectDetector:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("task") != TASK:
        raise ValueError(f"{path} is not an {TASK} checkpoint")
    model = ObjectDetector(Shape(**checkpoint["shape"])).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()
