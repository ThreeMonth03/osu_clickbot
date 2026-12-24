"""Sharpen predicted hit times with the beat of the music. Causal.

Notes nearly always fall on fractions of a beat. The beat is found from onset
strengths (sudden rises in loudness), which may come from the game's sound or
from the hit times already seen. It is only used after the notes on screen
have agreed with it for a while, so music that does not fit changes nothing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from osu_vision.perception.tracker import Track

# A tempo wrong by 0.05 drifts 2 ms over the eight seconds of memory.
BEATS_PER_MINUTE = np.arange(90.0, 240.0, 0.1)
# Regular onsets on the beat, on halves and on quarters support a tempo.
HARMONICS, HARMONIC_WEIGHTS = (1, 2, 4), (0.6, 0.8, 1.0)
PHASES = np.linspace(0, 1, 48, endpoint=False)


@dataclass(frozen=True)
class Beat:
    """Quarter beats lie at `phase_ms` plus multiples of `quarter_ms`."""

    quarter_ms: float
    phase_ms: float

    def offset(self, time_ms: float, division=1.0) -> float:
        """Signed distance to the nearest grid line, in milliseconds."""
        step = self.quarter_ms * division
        return (time_ms - self.phase_ms + step / 2) % step - step / 2


class BeatTracker:
    """Follow tempo and phase with a bank of fading resonators."""

    def __init__(self, memory_ms=8000.0, warm_up_ms=3000.0):
        self._period = 60_000 / BEATS_PER_MINUTE
        self._state = np.zeros((len(HARMONICS), len(self._period)), complex)
        self._turns = np.array(HARMONICS)[:, None] / self._period
        self._memory, self._warm_up = memory_ms, warm_up_ms
        self._first_ms: float | None = None
        self._last_ms = 0.0
        self._spin = [np.exp(2j * np.pi * k * PHASES) for k in HARMONICS]

    def add(self, time_ms: float, strength: float) -> None:
        if self._first_ms is None:
            self._first_ms = self._last_ms = time_ms
        fade = np.exp(-max(0.0, time_ms - self._last_ms) / self._memory)
        self._last_ms = max(time_ms, self._last_ms)
        self._state *= fade
        if strength > 0:
            angle = -2j * np.pi * self._turns * (time_ms - self._first_ms)
            self._state += strength * np.exp(angle)

    def beat(self) -> Beat | None:
        first = self._first_ms
        if first is None or self._last_ms - first < self._warm_up:
            return None
        weights = np.array(HARMONIC_WEIGHTS)
        best = int((weights @ np.abs(self._state)).argmax())
        state, period = self._state[:, best], float(self._period[best])
        fit = sum(
            weight * (value * spin).real
            for weight, value, spin in zip(
                weights, state, self._spin, strict=True
            )
        )
        rough = float(PHASES[int(np.argmax(fit))]) * period
        # The quarter-beat resonator knows the phase best, but not which
        # quarter is the beat.
        quarter = period / HARMONICS[-1]
        fine = -np.angle(state[-1]) / (2 * np.pi) * quarter
        phase = fine + round((rough - fine) / quarter) * quarter
        return Beat(quarter, first + float(phase))


@dataclass(frozen=True)
class Fusion:
    """How far to trust the beat."""

    # Low ARs and HD never give sure hit times, so many unsure ones may judge
    # the beat together: 20 random times agree this well once in 150 cases.
    sure_ms: float = 20.0
    judges: int = 20
    agreement: float = 0.5  # Length of their mean direction, 0 to 1.
    grid_ms: float = 4.0  # Expected error of the beat itself.
    # How likely notes lie on quarters, sixths and eighths of a beat. The rest
    # is for notes on neither.
    chances: tuple[tuple[float, float], ...] = (
        (1.0, 0.75),
        (2 / 3, 0.1),
        (0.5, 0.07),
    )


class Rhythm:
    """Compare notes with the beat, learn their offset, then correct them."""

    def __init__(self, fusion: Fusion | None = None, by_notes=False):
        self.fusion = fusion or Fusion()
        self.by_notes = by_notes  # Find the beat without any sound.
        self.beats = BeatTracker()
        self._beat: Beat | None = None
        self._judged: deque[float] = deque(maxlen=40)  # Sure hit times.
        self._offset_ms: float | None = None

    def fresh(self) -> Rhythm:
        """An empty copy with the same settings, for a new map."""
        return Rhythm(self.fusion, self.by_notes)

    @property
    def trusted(self) -> bool:
        return self._offset_ms is not None

    def judge(self, track: Track) -> None:
        """Remember a finished note, by its time as seen in the pixels."""
        if track.hit_ms is None or track.error_ms > self.fusion.sure_ms:
            return
        self._judged.append(track.hit_ms)
        if self.by_notes:
            self.beats.add(track.hit_ms, 1.0)

    def refresh(self) -> None:
        """Re-read the beat and check it against the finished notes."""
        self._beat, self._offset_ms = self.beats.beat(), None
        if self._beat is None or len(self._judged) < self.fusion.judges:
            return
        quarter = self._beat.quarter_ms
        gaps = np.array([self._beat.offset(hit) for hit in self._judged])
        mean = np.exp(2j * np.pi * gaps / quarter).mean()
        if abs(mean) >= self.fusion.agreement:
            self._offset_ms = float(np.angle(mean) / (2 * np.pi) * quarter)

    def nudge(self, track: Track) -> float:
        """How far the beat moves the hit time seen in the pixels."""
        hit = track.hit_ms
        if hit is None or self._beat is None or self._offset_ms is None:
            return 0.0
        spread = np.hypot(track.error_ms, self.fusion.grid_ms)
        elsewhere = 1 - sum(chance for _, chance in self.fusion.chances)
        weights, moves = [elsewhere / self._beat.quarter_ms], [0.0]
        for division, chance in self.fusion.chances:
            step = self._beat.quarter_ms * division
            gap = self._beat.offset(hit - self._offset_ms, division)
            for line in (gap - step, gap, gap + step):
                near = np.exp(-0.5 * (line / spread) ** 2)
                weights.append(chance * near / (spread * 2.5066))
                # Between the two estimates, nearer to the better one.
                moves.append(-line * (track.error_ms / spread) ** 2)
        return float(np.average(moves, weights=weights))
