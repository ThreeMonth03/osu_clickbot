"""Tell the notes on one spot apart, and when each of them is due.

The detector finds notes well, but where several lie on one spot it blends
them into one wrong reading. Unrolled around the centre of a note, its own
approach ring is a straight line, while the rings of notes beside it are
waves. A second, small network lists the straight lines. With HD there are no
rings: there it lists the notes by how far each has faded in and out.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Protocol

import cv2
import numpy as np

from osu_vision.frame import ring_approach
from osu_vision.perception.reading import Detection, unbiased

ANGLES, RADII = 64, 83
# In note radii: well inside a note, and just outside a ring that appears.
NEAREST, FARTHEST = 0.2, 4.3
# The answers: approach rings, the edge of the note itself, and with HD the
# rings that the notes would have.
RING, EDGE, FADED = 0, 1, 2
ENOUGH = 0.4  # The probability from which on a line counts.
# Two readings are of one ring when both the places and the values are close.
SAME_PLACE_PX, SAME_APPROACH = 4.0, 0.03
# Approaches at which notes with HD can be seen well enough to be labelled.
FADED_SEEN = 0.4, 0.87
RING_DOUBTS, FADED_DOUBTS = (0.006, 0.036), (0.02, 0.05)  # Sure, unsure.
# Measured edges until the size counts as known, and how far the detector may
# disagree with it. The network learned to cope with 12 percent.
FEWEST_SIZES, SIZE_LIMIT = 20, 0.1

_TURN = np.arange(ANGLES, dtype=np.float32) * (2 * np.pi / ANGLES)
_OUTWARDS = np.linspace(NEAREST, FARTHEST, RADII, dtype=np.float32)
_ACROSS = np.cos(_TURN)[:, None] * _OUTWARDS
_DOWN = np.sin(_TURN)[:, None] * _OUTWARDS


class RingReader(Protocol):
    """Unrolled pictures in; for each its answers, as odds per radius."""

    faded_bias: np.ndarray  # The typical error with HD, at BIAS_KNOTS.

    def __call__(self, pictures: np.ndarray) -> np.ndarray: ...


def bin_at(radius):
    """Where in the unrolled picture a line of this radius stands."""
    return (radius - NEAREST) / (FARTHEST - NEAREST) * (RADII - 1)


def radius_at(place):
    return place / (RADII - 1) * (FARTHEST - NEAREST) + NEAREST


def faded_radius(approach):
    """Where the network answers for a note with HD, which has no ring."""
    return 1 + 2.84 * approach


def faded_approach(radius):
    return (radius - 1) / 2.84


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
    """The radius and the probability of every line in one answer.

    The network learned lines with the profile of a bell curve. The logarithm
    of one is a parabola, and three values of that tell where its top is, even
    when the next line begins right beside it.
    """
    chance = 1 / (1 + np.exp(-odds.astype(np.float64)))
    beside = np.pad(chance, 1)
    peak = (chance >= beside[:-2]) & (chance > beside[2:]) & (chance > ENOUGH)
    found = []
    for middle in np.nonzero(peak)[0]:
        place = float(middle)
        if 0 < middle < RADII - 1:
            before, top, after = np.log(chance[middle - 1 : middle + 2])
            place += (before - after) / (2 * (before - 2 * top + after))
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
        """A spot with more notes than heads gets the missing ones.

        Heads for which nothing is listed keep their first reading.
        """
        if not heads:
            return heads
        typical = float(np.median([head.radius for head in heads]))
        known = self._known(typical)
        assumed = known or typical
        places = [(head.x, head.y) for head in heads]
        answers = self._read(unroll(pixels, places, assumed))
        edges = [_edge(answer[EDGE]) for answer in answers]
        seen = [edge for edge in edges if edge]
        self._sizes.extend(assumed * edge for edge in seen)
        size = float(np.median(seen)) if seen and not known else 1.0
        asked = [
            replace(head, radius=assumed * edge) if edge else head
            for head, edge in zip(heads, edges, strict=True)
        ]
        notes = [
            (chance, approach, head)
            for head, answer in zip(asked, answers, strict=True)
            for approach, chance in (
                _faded(answer[FADED], self._read.faded_bias)
                if head.hidden
                else _ringed(answer[RING], size)
            )
        ]
        found = _once_each(notes, asked)
        unread = [
            head
            for head in asked
            if not any(_together(head, other) for other in found)
        ]
        return unread + found


def _ringed(odds: np.ndarray, size: float):
    """The approach rings at one place, as (approach, probability)."""
    for ring, chance in listed(odds):
        yield ring_approach(ring / size), chance


def _faded(odds: np.ndarray, bias: np.ndarray):
    """The notes with HD at one place, as (approach, probability)."""
    for ring, chance in listed(odds):
        approach = faded_approach(ring)
        # Fainter notes had no label, so their readings stop at the limits.
        if FADED_SEEN[0] + 0.02 < approach < FADED_SEEN[1]:
            yield unbiased(approach, bias), chance


def _once_each(notes, asked: list[Detection]) -> list[Detection]:
    """The (chance, approach, head) without repetitions, surest first."""
    found: list[Detection] = []
    for chance, approach, head in sorted(notes, key=lambda note: -note[0]):
        known = any(
            abs(other.approach - approach) < SAME_APPROACH
            and _together(other, head)
            for other in found
        )
        if known:
            continue
        # The detector told sliders from circles: ask its closest reading.
        alike = min(
            (
                other
                for other in asked
                if other.hidden == head.hidden and _together(other, head)
            ),
            key=lambda other: abs(other.approach - approach),
        )
        sure, unsure = FADED_DOUBTS if head.hidden else RING_DOUBTS
        doubt = sure + (unsure - sure) * (1 - chance)
        found.append(
            replace(alike, x=head.x, y=head.y, approach=approach, doubt=doubt)
        )
    return found
