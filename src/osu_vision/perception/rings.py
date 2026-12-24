"""List every approach ring around a note, however many notes lie there.

The detector finds notes well, but where several lie on one spot it blends
their rings into one wrong reading. Unrolled around the centre of a note, its
own ring is a straight line, while the rings of notes beside it are waves. A
second, small network lists the straight lines.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import replace

import cv2
import numpy as np

from osu_vision.frame import RING_GROWTH
from osu_vision.perception.reading import Detection

ANGLES, RADII = 64, 72
# In note radii: just inside a note, and just outside a ring that appears.
NEAREST, FARTHEST = 0.7, 4.3
RING, EDGE = 0, 1  # Answers: approach rings, and the edge of the note itself.
ENOUGH = 0.4  # The probability from which on a line counts.
# Two readings are of one ring when both the places and the values are close.
SAME_PLACE_PX, SAME_APPROACH = 4.0, 0.03
SURE_DOUBT, UNSURE_DOUBT = 0.006, 0.036
# Measured edges until the size counts as known, and how far the detector may
# disagree with it. The network learned to cope with 12 percent.
FEWEST_SIZES, SIZE_LIMIT = 20, 0.1

_TURN = np.arange(ANGLES, dtype=np.float32) * (2 * np.pi / ANGLES)
_OUTWARDS = np.linspace(NEAREST, FARTHEST, RADII, dtype=np.float32)
_ACROSS = np.cos(_TURN)[:, None] * _OUTWARDS
_DOWN = np.sin(_TURN)[:, None] * _OUTWARDS

# Unrolled pictures in; for each the odds of a RING and an EDGE per radius.
RingReader = Callable[[np.ndarray], np.ndarray]


def bin_at(radius):
    """Where in the unrolled picture a line of this radius stands."""
    return (radius - NEAREST) / (FARTHEST - NEAREST) * (RADII - 1)


def radius_at(place):
    return place / (RADII - 1) * (FARTHEST - NEAREST) + NEAREST


def unroll(pixels: np.ndarray, places, radii) -> np.ndarray:
    """Pictures of (angle, radius, channel) around each place."""
    places = np.asarray(places, np.float32).reshape(-1, 2)
    size = np.broadcast_to(np.float32(radii), len(places))[:, None, None]
    x = (places[:, 0, None, None] + size * _ACROSS).reshape(-1, RADII)
    y = (places[:, 1, None, None] + size * _DOWN).reshape(-1, RADII)
    # OpenCV looks up at most four channels at once, and a frame has three.
    parts = [
        cv2.remap(
            pixels[..., first : first + 3].copy(), x, y, cv2.INTER_LINEAR
        )
        for first in range(0, pixels.shape[2], 3)
    ]
    channels = pixels.shape[2]
    joined = np.concatenate(parts, 2)
    return joined.reshape(len(places), ANGLES, RADII, channels)


def listed(odds: np.ndarray) -> list[tuple[float, float]]:
    """The radius and the probability of every line in one answer."""
    chance = 1 / (1 + np.exp(-odds.astype(np.float64)))
    beside = np.pad(chance, 1)
    peak = (chance >= beside[:-2]) & (chance > beside[2:]) & (chance > ENOUGH)
    found = []
    for middle in np.nonzero(peak)[0]:
        near = np.arange(max(0, middle - 2), min(RADII, middle + 3))
        place = (chance[near] * near).sum() / chance[near].sum()
        found.append((float(radius_at(place)), float(chance[middle])))
    return found


def _together(a: Detection, b: Detection) -> bool:
    return np.hypot(a.x - b.x, a.y - b.y) < SAME_PLACE_PX


def _edge(odds: np.ndarray) -> float | None:
    """The size of the note itself, unless other notes cover it."""
    lines = listed(odds)
    return max(lines, key=lambda line: line[1])[0] if lines else None


class RingEye:
    """Replace the approach of every head by the rings that are there.

    An approach is the size of a ring compared with that of its note, so an
    error of the note size shifts all of them. All notes of a map are equally
    large, which is why the measured edges are remembered.
    """

    def __init__(self, read: RingReader):
        self._read = read
        self._sizes: deque[float] = deque(maxlen=300)  # In frame pixels.

    def _known(self, typical: float) -> float | None:
        """The remembered size, unless the detector sees another one.

        A wrong size makes the wrong lines look like edges, so without this
        doubt a bad start would confirm itself for ever.
        """
        if len(self._sizes) < FEWEST_SIZES:
            return None
        known = float(np.median(self._sizes))
        if abs(known / typical - 1) > SIZE_LIMIT:
            self._sizes.clear()
            return None
        return known

    def look(
        self, heads: list[Detection], pixels: np.ndarray
    ) -> list[Detection]:
        """A spot with more rings than heads gets the missing notes.

        Heads whose ring cannot be seen, above all with HD, keep their first
        reading.
        """
        asked = [head for head in heads if not head.hidden]
        if not asked:
            return heads
        typical = float(np.median([head.radius for head in asked]))
        known = self._known(typical)
        assumed = known or typical
        places = [(head.x, head.y) for head in asked]
        answers = self._read(unroll(pixels, places, assumed))
        edges = [_edge(answer[EDGE]) for answer in answers]
        seen = [edge for edge in edges if edge]
        self._sizes.extend(assumed * edge for edge in seen)
        size = float(np.median(seen)) if seen and not known else 1.0
        asked = [
            replace(head, radius=assumed * edge) if edge else head
            for head, edge in zip(asked, edges, strict=True)
        ]
        rings = [
            (chance, (ring / size - 1) / RING_GROWTH, head)
            for head, answer in zip(asked, answers, strict=True)
            for ring, chance in listed(answer[RING])
        ]
        found = _notes_of(rings, asked)
        unread = [
            head
            for head in asked
            if not any(_together(head, other) for other in found)
        ]
        return [head for head in heads if head.hidden] + unread + found


def _notes_of(rings, asked: list[Detection]) -> list[Detection]:
    """One note per ring, however often it was seen. Surest rings first."""
    found: list[Detection] = []
    for chance, approach, head in sorted(rings, key=lambda ring: -ring[0]):
        known = any(
            abs(other.approach - approach) < SAME_APPROACH
            and _together(other, head)
            for other in found
        )
        if known:
            continue
        # The detector told sliders from circles: ask its closest reading.
        alike = min(
            (other for other in asked if _together(other, head)),
            key=lambda other: abs(other.approach - approach),
        )
        doubt = SURE_DOUBT + (UNSURE_DOUBT - SURE_DOUBT) * (1 - chance)
        found.append(
            replace(alike, x=head.x, y=head.y, approach=approach, doubt=doubt)
        )
    return found
