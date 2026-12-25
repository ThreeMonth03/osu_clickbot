"""Turn per-frame detections into predicted hit times. Pixels-only, causal.

Approach progress falls linearly to zero at the hit, so every reading of it is
an estimate of the hit time once the approach rate is known, and all notes of
a map share that rate. One clock domain throughout: callers pass the capture
clock, in milliseconds.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from osu_vision.perception.reading import Detection, Way, agreed

UNKNOWN_PREEMPT_MS = 700.0  # Until the first notes show the real one.
# Per ms: AR0 with HT is 1/2400, AR11 is 1/300.
RATES = 1 / 2700, 1 / 200
# One clearly seen note reaches this weight; a long mistake gets no more.
MOST_WEIGHT = 2e8


class Slope(NamedTuple):
    """How fast the approach of one note fell."""

    per_ms: float
    weight: float
    radius: float  # Of the note: what is not one has another size.


def _middle(slopes: list[Slope]) -> float:
    """The weighted median of sorted slopes."""
    total = np.cumsum([slope.weight for slope in slopes])
    return slopes[np.searchsorted(total, total[-1] / 2)].per_ms


@dataclass(frozen=True)
class Tracking:
    """Limits for deciding that two readings show the same note."""

    match_px: float = 6.0
    # The next note of a stack appears 2 pixels beside the one just hit.
    leaving_px: float = 1.4
    leaving_match_ms: float = 10.0
    match_ms: float = 36.0  # Between predicted hit times; streams are 65+.
    match_share: float = 0.1  # And this share of the time that is left.
    match_doubt: float = 2.0  # And this many expected reading errors.
    same_ms: float = 20.0  # No map asks for two presses this close together.
    crowd_px: float = 12.0  # Notes this close are easily mixed up.
    leaving_ms: float = 40.0  # A pressed note may stay in view this long.
    # Of 5,000 notes that were hit, 0.1 % were still seen this late. Once two
    # in a row are, the presses of a stream hit the wrong notes.
    standing_ms: float = 20.0
    standing_px: float = 3.0
    in_a_row_ms: float = 200.0
    attempts: int = 3  # How often one note may be pressed.
    again_ms: float = 40.0  # The next press on the same spot comes later.
    gone_ms: float = 40.0  # Unseen for this long: hit already, or a mistake.
    overdue_ms: float = 60.0  # An unseen note is given up this late.
    stale_ms: float = 120.0  # Until then it may still be found again.
    confirm: int = 3  # Readings before a note is believed.
    still_closing: float = 0.035  # The approach of a ring that surely moves.
    presence: float = 0.4  # Share of recent frames that must show it.
    fades_below: float = 0.65  # With HD, notes start to vanish at 0.6.
    watched: float = 0.1  # So much of their approach must have been seen.
    # With FL, notes leave the light: remember those that were read this often.
    remember_after: int | None = None
    floor_ms: float = 1.5  # No single reading is better than this.
    reading_error: float = 0.03  # Relative, on top of the doubt.
    rate_error: float = 0.03  # Relative uncertainty of a well known rate.
    # With HD the slope of a note misleads: rely on the map's rate instead.
    cut_rate_error: float = 0.005
    # All notes of a map are equally large. The flash of a hit is larger, and
    # what looks like a note inside a spinner is smaller.
    size_error: float = 0.04
    fewest_sizes: int = 3  # Notes until their size counts as known.
    fewest_cut: int = 8  # Notes with HD that may overrule the first one.
    cut_slowness: float = 0.93  # They never seemed faster than this shows.
    # The cursor waits on a note before the press, and hides one this small.
    tiny_px: float = 7.5
    covered_ms: float = 120.0
    # With HD a note fades while the next one of a stream still shows, almost
    # on the same spot. Its readings must not drag a well known note along.
    sure_after: int = 12  # Readings until the hit time counts as known.
    sure_ms: float = 30.0


@dataclass
class Track:
    """One note. Samples are (capture time, approach progress, doubt)."""

    x: float
    y: float
    radius: float = 18.0
    born_ms: float = 0.0
    last_seen_ms: float = 0.0
    samples: list[tuple[float, float, float]] = field(default_factory=list)
    slider_votes: float = 0.0
    hidden_votes: float = 0.0
    way: Way | None = None  # Of a slider.
    whole_ways: deque[Way] = field(default_factory=lambda: deque(maxlen=9))
    hit_ms: float | None = None
    error_ms: float = np.inf  # Expected error of the hit time.
    nudge_ms: float = 0.0  # Correction from the beat of the music.
    done_ms: float | None = None  # When it was pressed or given up.
    stood_ms: float = -np.inf  # When it was still seen after that.
    attempts: int = 1
    sightings: deque[bool] = field(default_factory=lambda: deque(maxlen=12))

    @property
    def done(self) -> bool:
        return self.done_ms is not None

    @property
    def presence(self) -> float:
        """In how many of the latest frames it was seen."""
        return sum(self.sightings) / max(1, len(self.sightings))

    @property
    def is_slider(self) -> bool:
        return self.slider_votes > 0

    def add_way(self, way: Way) -> None:
        """A slider grows, and others may hide it: the latest ones count."""
        if not way.whole:
            if not self.whole_ways:
                self.way = way
            return
        self.whole_ways.append(way)
        self.way = agreed(self.whole_ways)

    @property
    def due_ms(self) -> float:
        """When to press, or never while the hit time is unknown."""
        return np.inf if self.hit_ms is None else self.hit_ms + self.nudge_ms


def _straight(t: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Which readings lie on one line, even if a third of them do not.

    The ring of a note that crosses this one bends some readings.
    """
    half = len(t) // 2
    slope = np.median((a[half:] - a[:-half]) / (t[half:] - t[:-half]))
    rest = a - slope * t
    off = np.abs(rest - np.median(rest))
    return off <= 3 * np.median(off) + 0.003


class HitTracker:
    """Associate heads across frames and predict when each must be hit."""

    def __init__(self, tracking: Tracking | None = None):
        self.tracking = tracking or Tracking()
        self.tracks: list[Track] = []
        self.rate: float | None = None  # Approach progress lost per ms.
        self._rate_error = 0.2
        self.radius = 18.0  # Of the notes in frame pixels, as far as seen.
        # One vote per note: a long spinner must not outvote the notes.
        self._sizes: deque[float] = deque(maxlen=40)
        # Of notes that left: seen up to the hit, and cut short by HD.
        self._slopes: tuple[deque[Slope], deque[Slope]] = (
            deque(maxlen=60),
            deque(maxlen=60),
        )

    def update(self, now_ms: float, heads: list[Detection]) -> list[Track]:
        """Add one frame and return tracks ordered by predicted hit time."""
        for track, head in self._pair(now_ms, heads):
            self._measure(track, head, now_ms)
        if sizes := [*self._sizes, *(track.radius for track in self.tracks)]:
            self.radius = float(np.median(sizes))
        for track in self.tracks:
            seen = track.last_seen_ms == now_ms
            if seen or not self._faded(track, now_ms):
                track.sightings.append(seen)
            self._try_again(track, now_ms)
        self._fit_rate()
        if self.rate is not None:
            for track in self.tracks:
                self._predict(track, self.rate)
        self._forget(now_ms)
        ready = [
            track
            for track in self.tracks
            if not track.done
            and self._in_play(track, now_ms)
            and self._believed(track)
            and not self._already_hit(track)
        ]
        return self._without_ghosts(ready)

    def _fits(self, radius: float) -> bool:
        """Whether something this large may be a note of this map."""
        if len(self._sizes) < self.tracking.fewest_sizes:
            return True
        return abs(radius / self.radius - 1) < self.tracking.size_error

    def _faded(self, track: Track, now_ms: float) -> bool:
        """Whether HD, FL or the cursor explains that a note is not seen."""
        limits = self.tracking
        if track.hit_ms is None:  # Too few readings to know when it is due.
            return False
        if now_ms > track.due_ms + limits.overdue_ms:
            return False
        known = len(track.samples) >= (limits.remember_after or np.inf)
        known = known and not self._lit(track, now_ms)
        near = track.samples[-1][1] < limits.fades_below
        seen_ms = track.samples[-1][0] - track.samples[0][0]
        long = seen_ms * (self.rate or 0) > limits.watched
        waited = track.due_ms - track.last_seen_ms < limits.covered_ms
        covered = self.radius < limits.tiny_px and waited and long
        return known or covered or (track.hidden_votes > 0 and near and long)

    def _lit(self, track: Track, now_ms: float) -> bool:
        """With FL: the light is right here, so the note should be seen."""
        return any(
            other.last_seen_ms == now_ms
            and np.hypot(other.x - track.x, other.y - track.y)
            < self.tracking.crowd_px
            for other in self.tracks
            if other is not track
        )

    def _in_play(self, track: Track, now_ms: float) -> bool:
        """Still on screen a moment ago, or invisible for a good reason."""
        unseen = now_ms - track.last_seen_ms
        return unseen < self.tracking.gone_ms or self._faded(track, now_ms)

    def _try_again(self, track: Track, now_ms: float) -> None:
        """A note that still stands was not hit, and blocks the next ones."""
        limits = self.tracking
        if track.done_ms is None or track.last_seen_ms != now_ms:
            return
        if track.hidden_votes > 0:  # It vanished long ago; this is an effect.
            return
        since = now_ms - max(track.done_ms, track.due_ms)
        if since <= limits.standing_ms:
            return
        track.stood_ms = now_ms
        in_a_row = any(
            other is not track and now_ms - other.stood_ms < limits.in_a_row_ms
            for other in self.tracks
        )
        overdue = since > limits.leaving_ms or in_a_row
        if overdue and track.attempts < limits.attempts:
            track.done_ms = None
            track.attempts += 1

    def _believed(self, track: Track) -> bool:
        # Once its circle has closed there is nothing more to read, but a note
        # that was found late still has to be hit.
        read = len(track.samples)
        # The edge of a note that just appears can look like a closed ring.
        closing = track.samples[0][1] > self.tracking.still_closing
        if read > 1 and closing and track.hidden_votes <= 0:
            read = max(read, sum(track.sightings))
        enough = read >= self.tracking.confirm
        steady = track.presence >= self.tracking.presence
        # Rings tell notes apart well enough, and notes that cover each other
        # may look larger than they are.
        real = track.hidden_votes <= 0 or self._fits(track.radius)
        return enough and steady and real and track.hit_ms is not None

    def _without_ghosts(self, tracks: list[Track]) -> list[Track]:
        """Of tracks that cannot both be real, keep the surest; by time."""
        kept: list[Track] = []
        for track in sorted(tracks, key=lambda t: t.error_ms):
            if not any(self._clash(track, other) for other in kept):
                kept.append(track)
        return sorted(kept, key=lambda t: t.due_ms)

    def _clash(self, a: Track, b: Track) -> bool:
        limits = self.tracking
        apart = abs(a.due_ms - b.due_ms)
        if apart < limits.same_ms:
            return True
        crowded = np.hypot(a.x - b.x, a.y - b.y) < limits.crowd_px
        unsure = 2 * float(np.hypot(a.error_ms, b.error_ms))
        return bool(crowded and apart < min(unsure, 2 * limits.same_ms))

    def _already_hit(self, track: Track) -> bool:
        """Whether this is a second track of a note that was just pressed."""
        limits = self.tracking
        for other in self.tracks:
            if other.done_ms is None:
                continue
            gap = float(np.hypot(track.x - other.x, track.y - other.y))
            since = track.last_seen_ms - other.done_ms
            apart = track.due_ms - other.done_ms
            same = gap < limits.match_px and apart < limits.again_ms
            if same and since < limits.leaving_ms:
                return True
            twins = abs(track.due_ms - other.due_ms) < limits.same_ms
            if twins and gap < limits.crowd_px and since < limits.standing_ms:
                return True
        return False

    def _pair(self, now_ms, heads) -> list[tuple[Track, Detection]]:
        """Match heads to tracks, closest pairs first; open new tracks."""
        costs = sorted(
            (cost, h, t)
            for h, head in enumerate(heads)
            for t, track in enumerate(self.tracks)
            if (cost := self._cost(track, head, now_ms)) < np.inf
        )
        pairs, used_heads, used_tracks = [], set(), set()
        for _, h, t in costs:
            if h not in used_heads and t not in used_tracks:
                used_heads.add(h)
                used_tracks.add(t)
                pairs.append((self.tracks[t], heads[h]))
        for h, head in enumerate(heads):
            if h not in used_heads:
                track = Track(head.x, head.y, head.radius, now_ms, now_ms)
                self.tracks.append(track)
                pairs.append((track, head))
        return pairs

    def _cost(self, track: Track, head: Detection, now_ms) -> float:
        limits = self.tracking
        distance = float(np.hypot(track.x - head.x, track.y - head.y))
        leaving = track.done_ms is not None
        gone = leaving and now_ms - track.done_ms > 2 * limits.leaving_ms
        over_ms = max(track.done_ms or 0.0, track.due_ms)
        stands = leaving and now_ms - over_ms > limits.standing_ms
        reach = limits.leaving_px if leaving else limits.match_px
        reach = limits.standing_px if stands else reach
        if distance >= reach or gone:
            return np.inf
        # Until the rate is known, the approach may not jump instead.
        rate = self.rate or 1 / UNKNOWN_PREEMPT_MS
        ahead = max(0.0, head.approach) / rate
        gap = abs(ahead - self._expected(track, now_ms, rate))
        # The next note of a stack must not pass for the one just pressed, or
        # for one that HD already took away.
        unseen = now_ms - track.last_seen_ms > limits.gone_ms
        vanished = unseen and self._faded(track, now_ms)
        near = limits.same_ms if vanished else limits.match_ms
        near = limits.leaving_match_ms if leaving else near
        # The same reading error means more milliseconds at a low AR.
        doubt = limits.match_doubt * head.doubt / rate
        allowed = near + limits.match_share * ahead + doubt
        if self._sure(track):
            drift = abs(now_ms + ahead - track.due_ms)
            if drift > limits.sure_ms + doubt:
                return np.inf
        return distance / reach + gap / allowed if gap < allowed else np.inf

    def _sure(self, track: Track) -> bool:
        """Whether a note with HD is known better than any single reading."""
        limits = self.tracking
        rated = len(self._sizes) >= limits.fewest_sizes
        seen = len(track.samples) >= limits.sure_after
        return track.hidden_votes > 0 and rated and seen and not track.done

    @staticmethod
    def _expected(track: Track, now_ms: float, rate: float) -> float:
        """Milliseconds to the hit going by the latest readings only.

        Not by `hit_ms`: a wrong rate would then break every track into
        pieces too short to correct it. A note left standing stays at zero.
        """
        latest = track.samples[-5:]
        ahead = [t + max(0.0, a) / rate for t, a, _ in latest]
        return max(0.0, sum(ahead) / len(ahead) - now_ms)

    @staticmethod
    def _measure(track: Track, head: Detection, now_ms):
        track.last_seen_ms = now_ms
        if track.done:
            return
        blend = 1 / min(8, len(track.samples) + 1)
        track.x += (head.x - track.x) * blend
        track.y += (head.y - track.y) * blend
        track.radius += (head.radius - track.radius) * blend
        track.slider_votes += 1 if head.is_slider else -1
        track.hidden_votes += 1 if head.hidden else -1
        if head.way:
            track.add_way(head.way)
        overdue = track.hit_ms is not None and now_ms > track.hit_ms
        if not overdue:  # Later readings say nothing.
            track.samples.append((now_ms, head.approach, head.doubt))
            del track.samples[:-160]

    def _forget(self, now_ms):
        kept = []
        for track in self.tracks:
            # With HD a note is out of sight long before it is pressed, and
            # must still be known then: there may be a second track of it.
            last_ms = max(track.last_seen_ms, track.done_ms or -np.inf)
            recent = now_ms - last_ms < self.tracking.stale_ms
            waiting = not track.done and self._faded(track, now_ms)
            if recent or waiting:
                kept.append(track)
                continue
            if len(track.samples) >= self.tracking.confirm:
                self._sizes.append(track.radius)
            slope = self._slope(track)
            if slope is not None:
                self._slopes[track.hidden_votes > 0].append(slope)
        self.tracks = kept

    @staticmethod
    def _slope(track: Track) -> Slope | None:
        """How fast one track's approach falls, and how much to trust it."""
        if len(track.samples) < 4:
            return None
        t, a, doubt = np.array(track.samples).T
        if t[-1] - t[0] < 60:
            return None
        weight = _straight(t, a) / (0.01 + doubt) ** 2
        t = t - np.average(t, weights=weight)
        spread = float((weight * t**2).sum())
        if spread <= 0:
            return None
        a = a - np.average(a, weights=weight)
        slope = -float((weight * t * a).sum()) / spread
        return Slope(slope, min(spread, MOST_WEIGHT), track.radius)

    def _fit_rate(self):
        # Every object in a map shares one approach rate, so slopes are pooled.
        found: tuple[list[Slope], list[Slope]] = ([], [])
        for track in self.tracks:
            slope = self._slope(track)
            if slope is not None:
                found[track.hidden_votes > 0].append(slope)
        whole, cut = (
            sorted(
                slope
                for slope in [*old, *new]
                if RATES[0] < slope.per_ms < RATES[1]
                and self._fits(slope.radius)
            )
            for old, new in zip(self._slopes, found, strict=True)
        )
        # HD shows only the first half of an approach, which makes it seem
        # slow. It spares the first note of a map, and one is enough.
        enough = sum(slope.weight for slope in whole) >= MOST_WEIGHT / 2
        if pooled := whole if enough else sorted([*whole, *cut]):
            if len(cut) >= self.tracking.fewest_cut:
                # Seeming slow is one thing, but nothing makes notes seem fast:
                # the one that was seen to the end was read wrongly.
                seeming = self.tracking.cut_slowness * _middle(cut)
                pooled = cut if _middle(pooled) < seeming else pooled
            self.rate = _middle(pooled)
            # A rate that rests on one or two notes may be far off.
            notes = sum(slope.weight for slope in pooled) / MOST_WEIGHT
            self._rate_error = self.tracking.rate_error + 0.2 / (1 + notes)

    def _predict(self, track: Track, rate: float):
        """Fit the falling approach and find where it reaches zero.

        The line is a = level - slope * (t - now), with the shared rate as
        prior knowledge about the slope. A long track thus corrects a wrong
        rate, while a new one relies on it.
        """
        if len(track.samples) < 2:
            return
        now = track.samples[-1][0]
        t, a, doubt = np.array(track.samples).T
        t, a = now - t, np.maximum(a, 0)
        limits = self.tracking
        variance = (
            doubt**2
            + (limits.reading_error * a) ** 2
            + (limits.floor_ms * rate) ** 2
        )
        # Neighbouring frames repeat each other's errors: count few of them.
        weight = 1 / (4 * variance)
        cut = track.hidden_votes > 0
        rate_error = limits.cut_rate_error if cut else self._rate_error
        estimates = a - rate * t
        centre = np.median(estimates[-12:])
        far = np.abs(estimates - centre) > np.maximum(
            12 * rate, 3 * np.sqrt(variance) + 3 * rate_error * rate * t
        )
        if not far.all():
            weight[far] = 0
        prior = 1 / (rate_error * rate) ** 2
        total, first = weight.sum(), (weight * t).sum()
        second = (weight * t * t).sum() + prior
        above, across = (weight * a).sum(), (weight * t * a).sum()
        across += prior * rate
        scale = total * second - first**2
        level = (second * above - first * across) / scale
        slope = (total * across - first * above) / scale
        slope = float(np.clip(slope, 0.6 * rate, 1.6 * rate))
        ahead = max(0.0, float(level)) / slope
        track.hit_ms = now + ahead
        spread = second + 2 * ahead * first + ahead**2 * total
        track.error_ms = float(np.sqrt(spread / scale)) / slope
