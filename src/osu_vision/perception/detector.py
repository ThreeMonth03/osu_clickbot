"""The network and its loss: BGR frames -> maps that `reading` decodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from osu_vision.frame import (
    APPROACH,
    ARMS,
    ARROW,
    BALL,
    BODY,
    CHANNELS,
    DOUBT,
    HEAD,
    HIDDEN,
    HISTORY_LAGS_MS,
    IS_SLIDER,
    MAPS,
    NOTES,
    OFFSETS,
    PEAKS,
    SIZE,
    TURNS,
    WAY,
    WAY_DOUBT,
    WAY_PX,
    WAY_UNIT_PX,
)
from osu_vision.perception.reading import BIAS_KNOTS

TASK = "object_detector_v6"
FINER = 2  # Output cells per side of one stride-4 feature.
ARM_UNIT_PX = 8.0  # Being so far off costs as much as not seeing a slider.
BODY_WEIGHT = 4  # A gap in a body stops the walk along it.
# A batch that shows hardly any arrows or bodies must not shout about them.
FEWEST_ARROWS, FEWEST_CELLS = 8, 200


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
            output.get_parameter("bias")[: MAPS.stop * FINER**2] = -4.0

    def forward(self, x):
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
        for layer, skip in zip(self.up, reversed(skips[1:-1]), strict=True):
            x = functional.interpolate(x, scale_factor=2.0, mode="nearest")
            x = layer(torch.cat([x, skip], 1))
        return self.head(x)


def _heatmap_loss(logits, truth, weight, maps, fewest=1):
    """Focal loss that is mild near a peak, over some of the maps."""
    logits, truth, weight = logits[:, maps], truth[:, maps], weight[:, maps]
    positive = truth.eq(1).float() * weight
    probability = logits.sigmoid()
    hit = positive * (1 - probability) ** 2 * functional.logsigmoid(logits)
    empty = weight * (1 - positive) * (1 - truth) ** 4 * probability**2
    total = hit + empty * functional.logsigmoid(-logits)
    return -total.sum() / positive.sum().clamp(min=fewest)


def _way_loss(output, target, balls, heads):
    """How well the way of every slider is read, on the scale of its parts."""
    sliders = (balls + heads * target[:, IS_SLIDER]).clamp(max=1)
    count = sliders.sum().clamp(min=1)
    # A quarter of the distance is as bad far away as a few pixels nearby.
    far = output.new_tensor(WAY_PX).repeat_interleave(2) / 4 + 4
    apart = (output[:, WAY] - target[:, WAY]).abs() * WAY_UNIT_PX
    error = (apart / far[None, :, None, None]).mean(1)
    doubt = output[:, WAY_DOUBT].clamp(-4, 2)
    turning = functional.binary_cross_entropy_with_logits(
        output[:, TURNS], target[:, TURNS], reduction="none"
    )
    total = error + 0.2 * (error * torch.exp(-doubt) + doubt) + 0.3 * turning
    return (total * sliders).sum() / count


def _body_loss(output, target, weight):
    """Where sliders are, and where each of their cells leads to."""
    truth = target[:, BODY]
    found = functional.binary_cross_entropy_with_logits(
        output[:, BODY], truth, reduction="none"
    )
    count = (truth * weight).sum().clamp(min=FEWEST_CELLS)
    arms = output[:, ARMS]
    either = [
        (arms - order).abs().sum(1)
        for order in (target[:, ARMS], target[:, ARMS].roll(2, 1))
    ]
    apart = torch.minimum(*either) * WAY_UNIT_PX / ARM_UNIT_PX
    missed = found * (1 + (BODY_WEIGHT - 1) * truth)
    return ((missed + apart * truth) * weight).sum() / count


def detector_loss(output, target, weight):
    """Heatmaps everywhere; the other channels only at labelled centres."""
    positive = target[:, PEAKS].eq(1).float() * weight[:, PEAKS]
    heads = positive[:, HEAD]
    head_count = heads.sum().clamp(min=1)
    located = (heads + positive[:, BALL]).clamp(max=1)
    offsets = (output[:, OFFSETS] - target[:, OFFSETS]).abs().sum(1) * located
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
        _heatmap_loss(output, target, weight, NOTES)
        + _heatmap_loss(output, target, weight, ARROW, FEWEST_ARROWS)
        + offsets.sum() / located.sum().clamp(min=1)
        + 8 * (error * closeness * heads).sum() / head_count
        + 0.2 * likelihood.sum() / head_count
        + 2 * (size * heads).sum() / head_count
        + 0.3 * (trait.sum(1) * heads).sum() / head_count
        + _way_loss(output, target, positive[:, BALL], heads)
        + 0.25 * _body_loss(output, target, weight[:, BODY])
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


class TorchNetwork:
    """A loaded detector as the plain function that live code calls."""

    def __init__(self, model: ObjectDetector):
        self.lags_ms = model.shape.lags_ms
        self.approach_bias = model.approach_bias.cpu().numpy()
        self._model = model
        self._device = next(model.parameters()).device

    def __call__(self, pixels: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(pixels).to(self._device).permute(2, 0, 1)[None]
        with torch.inference_mode():
            return self._model(x.float() / 255)[0].cpu().numpy()


def load_network(path, device) -> TorchNetwork:
    return TorchNetwork(load_detector(path, device))
