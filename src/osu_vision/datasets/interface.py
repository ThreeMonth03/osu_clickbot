"""Everything drawn around the playfield, and screens without one."""

from __future__ import annotations

import cv2
import numpy as np

from osu_vision.datasets import drawing
from osu_vision.frame import HEIGHT, WIDTH

WORD_ROWS = 6, 8, 20, HEIGHT - 18, HEIGHT - 6, HEIGHT - 2


class Interface:
    """HUD text and score panels; the same for every frame of a sequence."""

    def __init__(self, rng: np.random.Generator):
        self._panel = None
        if rng.random() < 0.7:
            self._panel = int(rng.integers(0, 56)), int(rng.integers(20, 90))
        self._words = [
            (
                "".join(
                    rng.choice(
                        list("0123456789x%.abcdef"), rng.integers(2, 14)
                    )
                ),
                (
                    int(rng.integers(-10, WIDTH - 26)),
                    int(rng.choice(WORD_ROWS)),
                ),
                int(rng.integers(120, 255)),
            )
            for _ in range(rng.integers(0, 4))
        ]
        if rng.random() < 0.3:  # The line that names a replay.
            words = "".join(rng.choice(list("abcdeimnoprstu [()]-"), 90))
            spot = int(rng.integers(-200, 250)), 6
            self._words.append((words, spot, 230))
        self._blur = rng.uniform(0.3, 0.8) if rng.random() < 0.3 else 0.0

    def draw(self, image) -> None:
        if self._panel:
            y, width = self._panel
            cv2.rectangle(image, (0, y), (width, y + 11), (20, 60, 40), -1)
            drawing.text(image, "Guest 98", (6, y + 8), 0.25, 190)
        for words, origin, level in self._words:
            size = 0.3 if len(words) < 20 else 0.18
            drawing.text(image, words, origin, size, level)

    def finish(self, image) -> np.ndarray:
        if not self._blur:
            return image
        return cv2.GaussianBlur(image, (3, 3), self._blur)


def render_menu(rng: np.random.Generator) -> np.ndarray:
    """A screen with nothing to hit: panels, text, badges and rings."""
    coarse = rng.integers(0, rng.integers(20, 200), (3, 4, 3)).astype(np.uint8)
    image = cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    for _ in range(rng.integers(1, 7)):
        x, y = map(int, (rng.integers(-20, WIDTH), rng.integers(-20, HEIGHT)))
        w, h = map(int, rng.integers(8, 150, 2))
        colour = tuple(map(int, rng.integers(10, 230, 3)))
        cv2.rectangle(image, (x, y), (x + w, y + h), colour, -1)
    for _ in range(rng.integers(0, 5)):
        centre = rng.uniform((0, 0), (WIDTH, HEIGHT))
        colour = tuple(map(int, rng.integers(60, 256, 3)))
        width = int(rng.integers(1, 9)) if rng.random() < 0.8 else -1
        drawing.ring(image, centre, rng.uniform(4, 60), colour, width, 0.9)
    letters = list("0123456789SABx,.%abc ")
    for _ in range(rng.integers(1, 9)):
        words = "".join(rng.choice(letters, rng.integers(1, 16)))
        origin = (rng.integers(-5, WIDTH - 26), rng.integers(8, HEIGHT))
        size = float(rng.choice([0.25, 0.3, 0.4, 0.7, 1.2]))
        drawing.text(image, words, origin, size, int(rng.integers(120, 256)))
    return image
