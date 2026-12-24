"""The health bar of the SIMULATED game, after osu!lazer's rules.

Health drains all the time and every note gives some back. As in lazer, the
drain is chosen so that a perfect run of this chart just touches a floor,
which HP 10 puts at 40%. Slider ticks and spinner bonuses are left out, so a
real map can be a little kinder.
"""

from __future__ import annotations

import numpy as np

from osu_vision.datasets.beatmap import SLIDER, SPINNER, Chart

GREAT_GAIN, OK_GAIN, MEH_GAIN = 0.03, 0.011, 0.002
TAIL_GAIN = 0.02
COMBO_GAINS = (0.03, 0.05, 0.07)  # Some 50 or miss, some 100, all 300.
SEARCH_STEPS = 40


def at_difficulty(value: float, low: float, middle: float, high: float):
    """osu!'s scale: three anchors at 0, 5 and 10."""
    end = high if value > 5 else low
    return middle + (end - middle) * abs(value - 5) / 5


class Health:
    def __init__(self, chart: Chart):
        self._cost = at_difficulty(chart.drain_rate, 0.03, 0.125, 0.2)
        floor = at_difficulty(chart.drain_rate, 0.99, 0.9, 0.4)
        objects = chart.objects
        self._ends_combo = [
            i + 1 == len(objects) or objects[i + 1].new_combo
            for i in range(len(objects))
        ]
        self._begin = objects[0].start_ms
        self._until = objects[-1].end_ms
        self._drain = _drain_for(self._perfect(chart), floor)
        self.value = self.lowest = 1.0
        self.failed_ms: float | None = None
        self._combo = 2  # Index into COMBO_GAINS.

    def _perfect(self, chart: Chart) -> np.ndarray:
        """Gaps and gains of a run without mistakes."""
        rows, last = [], self._begin
        for obj, ends in zip(chart.objects, self._ends_combo, strict=True):
            judged_ms = obj.end_ms if obj.kind == SPINNER else obj.start_ms
            gain = GREAT_GAIN + COMBO_GAINS[2] * ends
            rows.append((judged_ms - last, gain))
            last = judged_ms
            if obj.kind == SLIDER:
                rows.append((obj.end_ms - last, TAIL_GAIN))
                last = obj.end_ms
        return np.array(rows).reshape(-1, 2)

    def drain(self, before_ms: float, now_ms: float) -> None:
        begin = max(before_ms, self._begin)
        elapsed = min(now_ms, self._until) - begin
        self._change(-self._drain * max(0.0, elapsed), now_ms)

    def judged(self, index: int, result: int, now_ms: float) -> None:
        """Count a note, slider head or spinner: 300, 100, 50 or 0."""
        gain = {300: GREAT_GAIN, 100: OK_GAIN, 50: MEH_GAIN}.get(
            result, -self._cost
        )
        self._combo = min(self._combo, {300: 2, 100: 1}.get(result, 0))
        if self._ends_combo[index]:
            gain += COMBO_GAINS[self._combo] if result else 0.0
            self._combo = 2
        self._change(gain, now_ms)

    def tail_kept(self, now_ms: float) -> None:
        self._change(TAIL_GAIN, now_ms)

    def _change(self, by: float, now_ms: float) -> None:
        self.value = min(1.0, self.value + by)
        self.lowest = min(self.lowest, self.value)
        if self.value <= 0 and self.failed_ms is None:
            self.failed_ms = now_ms


def _lowest(rows: np.ndarray, drain: float) -> float:
    health = lowest = 1.0
    for gap, gain in rows:
        health -= gap * drain
        lowest = min(lowest, health)
        health = min(1.0, health + gain)
    return lowest


def _drain_for(rows: np.ndarray, floor: float) -> float:
    """Health per ms that takes a perfect run down to the floor."""
    if len(rows) < 2:
        return 0.0
    gentle, harsh = 0.0, 1.0
    for _ in range(SEARCH_STEPS):
        middle = (gentle + harsh) / 2
        if _lowest(rows, middle) > floor:
            gentle = middle
        else:
            harsh = middle
    return gentle
