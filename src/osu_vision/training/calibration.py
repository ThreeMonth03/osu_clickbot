"""Measure and store how far a trained network misreads the approach.

Networks pull their readings towards the middle: a far note seems nearer and
a near one farther. That is small for one reading, but it flattens the slope,
and with HD the hit time is extrapolated from the first half of the approach.
"""

from __future__ import annotations

import numpy as np
import torch

from osu_vision.frame import APPROACH, HEAD, HIDDEN
from osu_vision.perception.detector import ObjectDetector
from osu_vision.perception.reading import BIAS_KNOTS

FEWEST_READINGS = 40  # Per knot; with fewer the nearest knot is used.


def readings(output, target, weight) -> np.ndarray:
    """Rows of (hidden, true approach, error) for every labelled note."""
    clip, row, column = np.nonzero((target[:, HEAD] == 1) & (weight[:, 0] > 0))
    truth = target[clip, APPROACH, row, column]
    error = output[clip, APPROACH, row, column] - truth
    return np.stack([target[clip, HIDDEN, row, column], truth, error], 1)


def bias_of(rows: np.ndarray) -> np.ndarray:
    """The median error at every knot, for one kind of note."""
    half = (BIAS_KNOTS[1] - BIAS_KNOTS[0]) / 2
    known, bias = [], []
    for knot in BIAS_KNOTS:
        near = rows[np.abs(rows[:, 1] - knot) <= half]
        if len(near) >= FEWEST_READINGS:
            known.append(knot)
            bias.append(np.median(near[:, 2]))
    return np.interp(BIAS_KNOTS, known, bias) if known else 0 * BIAS_KNOTS


def calibrate(model: ObjectDetector, arrays, device: str) -> None:
    """Fill the network's bias table from clips it has not learned."""
    pixels, target, weight = arrays
    channels = 3 * len(model.shape.lags_ms)
    model.to(device).eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(pixels), 32):
            part = slice(start, start + 32)
            x = torch.from_numpy(pixels[part][..., :channels]).to(device)
            output = model(x.permute(0, 3, 1, 2).float() / 255).cpu().numpy()
            rows.append(readings(output, target[part], weight[part]))
    found = np.concatenate(rows)
    table = [bias_of(found[found[:, 0] == hidden]) for hidden in (0, 1)]
    model.approach_bias.copy_(torch.from_numpy(np.array(table)))
