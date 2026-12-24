"""Subpixel drawing helpers shared by every synthetic picture."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from osu_vision.frame import HEIGHT, WIDTH

SHIFT = 4  # OpenCV fixed-point fractional bits, for subpixel drawing.
# FL as in lazer: it is dark from 1.4 radii on, and dim while a slider is held.
LIGHT_EDGE, LIGHT_DIMMED = 0.4, 0.2
_ROWS, _COLUMNS = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)


def fixed(point) -> tuple[int, int]:
    x, y = (round(float(v) * (1 << SHIFT)) for v in point)
    return x, y


def fixed_line(points) -> np.ndarray:
    return np.round(np.asarray(points) * (1 << SHIFT)).astype(np.int32)


def blend(image, draw: Callable[[np.ndarray], None], alpha: float) -> None:
    if alpha >= 0.99:
        draw(image)
    elif alpha > 0.01:
        layer = image.copy()
        draw(layer)
        cv2.addWeighted(layer, alpha, image, 1 - alpha, 0, dst=image)


def _box(centre, reach: float) -> tuple[slice, slice]:
    column, row = float(centre[0]), float(centre[1])
    return (
        slice(max(0, int(row - reach)), max(0, int(row + reach) + 2)),
        slice(max(0, int(column - reach)), max(0, int(column + reach) + 2)),
    )


def ring(image, centre, radius, colour, width, alpha) -> None:
    """Draw a circle outline `width` pixels wide, or a disc when negative.

    OpenCV only knows whole pixels, which would merge the thin outlines of
    stacked notes; here every pixel gets the share the ring covers.
    """
    reach = radius + max(0.0, width) / 2 + 1
    box = _box(centre, reach)
    part = image[box]
    if alpha <= 0.01 or not part.size:
        return
    across, down = _COLUMNS[box] - centre[0], _ROWS[box] - centre[1]
    apart = cv2.magnitude(across.astype(np.float32), down.astype(np.float32))
    if width < 0:
        cover = radius + 0.5 - apart
    else:
        cover = width / 2 + 0.5 - np.abs(apart - radius)
    cover = (np.clip(cover, 0, min(1.0, abs(width))) * alpha)[..., None]
    part[:] = part + (np.array(colour, np.float32) - part) * cover


def text(image, words, origin, size, level) -> None:
    spot = (int(origin[0]), int(origin[1]))
    cv2.putText(image, words, spot, 0, size, (level,) * 3, 1, cv2.LINE_AA)


def cursor(image, point, previous) -> None:
    """The lab skin's cyan cursor with a short trail behind it."""
    line, spot = cv2.LINE_AA, fixed(point)
    layer = np.zeros_like(image)
    cv2.line(layer, fixed(previous), spot, (200, 200, 0), 5, line, SHIFT)
    cv2.circle(layer, spot, 6 << SHIFT, (235, 235, 20), -1, line, SHIFT)
    layer = cv2.GaussianBlur(layer, (5, 5), 1.4)
    cv2.circle(layer, spot, 3 << SHIFT, (255, 255, 235), -1, line, SHIFT)
    np.maximum(image, layer, out=image)


def spotlight(image: np.ndarray, centre, radius: float, dimmed: bool) -> None:
    """The FL mod: full light up to the radius, then a soft edge."""
    apart = np.hypot(_COLUMNS - centre[0], _ROWS - centre[1])
    edge = np.clip((apart / radius - 1) / LIGHT_EDGE, 0, 1)
    light = 1 - edge * edge * (3 - 2 * edge)
    image[:] = image * (light * (LIGHT_DIMMED if dimmed else 1))[..., None]
