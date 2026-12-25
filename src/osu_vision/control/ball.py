"""Where a slider ball will be when the cursor can get there.

What a frame shows is old, and the hands need time. A fast slider is over
before a cursor that only runs after its ball gets anywhere near the end. So
the way is taken from the picture, and the ball is expected along it. Times
are milliseconds on the capture clock, points are complex frame pixels.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import pairwise
from math import inf

from osu_vision.perception.reading import Detection, Way, agreed


@dataclass(frozen=True)
class Line:
    """A way as corners, with the distance passed at each of them."""

    corners: tuple[complex, ...]
    passed: tuple[float, ...]

    @classmethod
    def through(cls, corners) -> Line:
        kept, passed = [corners[0]], [0.0]
        for before, after in pairwise(corners):
            if after != before:
                kept.append(after)
                passed.append(passed[-1] + abs(after - before))
        return cls(tuple(kept), tuple(passed))

    @property
    def length(self) -> float:
        return self.passed[-1]

    def at(self, distance: float) -> complex:
        """The point after this distance, or the nearer end."""
        if distance <= 0:
            return self.corners[0]
        places = list(zip(self.passed, self.corners, strict=True))
        for (begin, start), (stop, end) in pairwise(places):
            if distance < stop:
                share = (distance - begin) / (stop - begin)
                return start + share * (end - start)
        return self.corners[-1]

    def after(self, spot: complex) -> tuple[Line, float]:
        """What is left behind the nearest point, and how far off that is."""
        nearest, off, index = self.corners[-1], inf, len(self.corners)
        for number, (start, end) in enumerate(pairwise(self.corners), 1):
            along = end - start
            share = ((spot - start) * along.conjugate()).real / abs(along) ** 2
            point = start + min(max(share, 0.0), 1.0) * along
            if abs(spot - point) < off:
                nearest, off, index = point, abs(spot - point), number
        if off == inf:  # There is no more than one corner.
            off = abs(spot - nearest)
        return Line.through([nearest, *self.corners[index:]]), off


@dataclass(frozen=True)
class Following:
    """How to tell the speed of a ball."""

    typical_px_ms: float = 0.3  # Before any slider was followed.
    # Of 132,000 sliders of the training charts, nearly all took this share of
    # the time until the next note, unless that was long.
    shares: tuple[float, float] = (0.5, 0.8)
    long_ms: float = 700.0
    prior_ms: float = 6.0  # The usual speed counts as so much watching.
    turn_px: float = 1.5  # Less may be an error of the reading.
    fastest_px_ms: float = 3.0
    sure_ms: float = 15.0  # Watched for this long, its speed is known.
    astray_px: float = 5.0  # So far beside a way, the ball proves it wrong.
    readings: int = 7  # So many of its ways are compared.
    head_counts: int = 2  # What was seen before it rolled, as readings.
    end_px: float = 1.5  # The end may be this much further than it seems.
    surely_ends: float = -1.0  # Turning is this unlikely, as log odds.


class Ball:
    """A slider ball that may appear where a note was just pressed."""

    def __init__(
        self,
        start_ms: float,
        spot: complex,
        way: Way | None = None,
        speed: float = 0.0,
        expected: bool = True,  # The note looked like a slider.
    ):
        self.start_ms, self.position = start_ms, spot
        self.expected = expected
        self.visible = False
        self.seen_ms = -inf
        self.following = Following()
        self._usual = speed
        self._travelled = 0.0  # Until it was seen last.
        self._behind = Line.through([spot])  # From the ball to the last turn.
        self._ahead = self._behind
        # Whole ways as points on the frame; without any, no end is known.
        self._ways: deque[Way] = deque(maxlen=self.following.readings)
        if way is not None:
            self._look_ahead(way, self.following.head_counts)

    @property
    def speed(self) -> float:
        """A slider keeps one speed, so all of its way counts."""
        watched = max(0.0, self.seen_ms - self.start_ms)
        prior = self.following.prior_ms
        speed = (self._travelled + self._usual * prior) / (watched + prior)
        return min(speed, self.following.fastest_px_ms)

    @property
    def end_ms(self) -> float:
        """When it is over, as far as anybody can tell."""
        if not self._ways or self._turning > self.following.surely_ends:
            return inf
        if not self.speed or not self._ahead.length:
            return inf
        if self.seen_ms - self.start_ms < self.following.sure_ms:
            return inf
        left = self._ahead.length + self.following.end_px
        return self._since_ms + left / self.speed

    @property
    def _turning(self) -> float:
        return agreed(self._ways).turns if self._ways else 0.0

    @property
    def _turns(self) -> bool:
        return self._turning > 0

    @property
    def _since_ms(self) -> float:
        return max(self.seen_ms, self.start_ms)

    def at(self, moment_ms: float, trailing: float = 0.0) -> complex:
        """Where it is likely to be, less this far behind."""
        rolled = max(0.0, moment_ms - self._since_ms) * self.speed - trailing
        beyond = rolled - self._ahead.length
        if rolled < 0:
            return self._behind.at(-rolled)
        if beyond <= 0 or not self._turns:
            return self._ahead.at(rolled)
        if beyond <= self._ahead.length:
            return self._ahead.at(self._ahead.length - beyond)
        return self._behind.at(beyond - self._ahead.length)

    def velocity(self, moment_ms: float) -> complex:
        return (self.at(moment_ms + 4) - self.at(moment_ms - 4)) / 8

    def add(self, now_ms: float, ball: Detection) -> None:
        """Take in where a frame shows the ball."""
        spot = complex(ball.x, ball.y)
        step = spot - self.position
        aims = self._ahead.at(8.0) - self.position
        back = (step * aims.conjugate()).real < 0
        if back and abs(step) > self.following.turn_px and self._turns:
            end = self._ahead.corners[-1]
            self._travelled += self._ahead.length + abs(end - spot)
            # It goes back where it came from.
            self._ahead = self._behind
            self._behind = Line.through([spot, end])
            self._ways.clear()
            self._ways.append(Way(self._ahead.corners, 0.0, True))
            self._ahead, _ = self._ahead.after(spot)
        else:
            rest, off = self._ahead.after(spot)
            if off > self.following.astray_px:
                self._ways.clear()
                self._travelled += abs(step)
            else:  # Errors of the reading would only ever add up as steps.
                self._travelled += self._ahead.length - rest.length
            self._ahead = rest
            self._behind = Line.through([spot, *self._behind.corners])
        self.position, self.seen_ms, self.visible = spot, now_ms, True
        if ball.way is not None:
            self._look_ahead(ball.way)

    def _look_ahead(self, way: Way, count: int = 1) -> None:
        """With HD the slider fades, so whole ways from before still count."""
        here = self.position
        points = here, *(here + step for step in way.steps)
        if way.whole:
            self._ways.extend([Way(points, way.turns, True)] * count)
            points = agreed(self._ways).steps
        if way.whole or not self._ways:
            self._ahead, _ = Line.through(points).after(here)


class Pace:
    """What speed to expect of the next slider."""

    def __init__(self, following: Following | None = None):
        self.following = following or Following()
        self._latest = self.following.typical_px_ms

    def learn(self, ball: Ball) -> None:
        """Remember a ball that was seen for some time."""
        if ball.seen_ms - ball.start_ms > self.following.prior_ms:
            self._latest = ball.speed

    def expect(self, way: Way | None, until_next_ms: float) -> float:
        """As fast as the last one, if that fits before the next note."""
        if way is None:
            return self._latest
        turns = way.turns > 0
        length = Line.through([0j, *way.steps]).length * (2 if turns else 1)
        slowest, fastest = (
            length / max(1.0, share * until_next_ms)
            for share in reversed(self.following.shares)
        )
        # It may turn more than once, or be followed by a break.
        if turns or until_next_ms > self.following.long_ms:
            fastest = inf
        return min(max(self._latest, slowest), fastest)
