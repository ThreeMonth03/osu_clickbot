import numpy as np
import pytest
import torch

from osu_vision.frame import APPROACH, CHANNELS, HEAD, HIDDEN
from osu_vision.perception.detector import ObjectDetector, Shape
from osu_vision.perception.reading import decode
from osu_vision.training.calibration import calibrate


class Flattening(ObjectDetector):
    """Reads every approach too close to the middle, and worse with HD."""

    def __init__(self, target):
        super().__init__(Shape(history=False, widths=(4, 4, 4, 4, 4)))
        self.answers = torch.from_numpy(misread(target))

    def forward(self, x):
        part, self.answers = self.answers[: len(x)], self.answers[len(x) :]
        return part


def misread(target):
    output = target.copy()
    output[:, :3] = np.where(target[:, :3] == 1, 5.0, -5.0)
    share = np.where(target[:, HIDDEN] > 0, 0.8, 0.9)
    output[:, APPROACH] = 0.5 + share * (target[:, APPROACH] - 0.5)
    output[:, HIDDEN] = np.where(target[:, HIDDEN] > 0, 3.0, -3.0)
    return output


def labels(count, rng):
    target = np.zeros((count, CHANNELS, 24, 32), np.float32)
    target[:, HEAD, 10, 10] = 1
    target[:, APPROACH, 10, 10] = rng.random(count)
    target[:, HIDDEN, 10, 10] = np.arange(count) % 2
    return target


def test_calibration_removes_the_pull_towards_the_middle():
    rng = np.random.default_rng(0)
    target = labels(1600, rng)
    pixels = np.zeros((1600, 48, 64, 3), np.uint8)
    weight = np.ones((1600, 3, 24, 32), np.uint8)
    model = Flattening(target)
    calibrate(model, (pixels, target, weight), "cpu")
    fresh = labels(40, rng)
    bias = model.approach_bias.numpy()
    for output, truth in zip(misread(fresh), fresh, strict=True):
        (head,), _, _ = decode(output, approach_bias=bias)
        assert head.approach == pytest.approx(
            truth[APPROACH, 10, 10], abs=0.03
        )


def test_a_kind_of_note_never_seen_stays_uncorrected():
    target = labels(400, np.random.default_rng(1))
    target[:, HIDDEN] = 0
    model = Flattening(target)
    pixels = np.zeros((400, 48, 64, 3), np.uint8)
    weight = np.ones((400, 3, 24, 32), np.uint8)
    calibrate(model, (pixels, target, weight), "cpu")
    assert model.approach_bias[0].abs().max() > 0.02
    assert model.approach_bias[1].abs().max() == 0
