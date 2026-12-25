"""Turn tracked objects into cursor and button commands.

Pure logic on one clock (milliseconds) and frame pixels. This module only
returns data; it imports no input API, so using it cannot move the mouse or
press keys. Points are complex numbers, as in `motion`.
"""

from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
from itertools import pairwise
from math import cos, inf, pi, sin

import numpy as np

from osu_vision.control.command import Command
from osu_vision.control.motion import Motion, MotionLimits, shorten
from osu_vision.frame import CENTRE_X, CENTRE_Y
from osu_vision.perception.perception import Sight
from osu_vision.perception.reading import Detection
from osu_vision.perception.tracker import Track

CENTRE = complex(CENTRE_X, CENTRE_Y)


@dataclass(frozen=True)
class Press:
    """One key press: when, and where the cursor really was."""

    at_ms: float
    x: float
    y: float
    is_slider: bool


@dataclass(frozen=True)
class Timing:
    lead_ms: float = 0.0  # Press this early to cancel a constant latency.
    # A key is held at least this long, unless the next press comes first. An
    # unnoticed slider shows its ball by then.
    tap_ms: float = 120.0
    slider_tap_ms: float = 160.0  # Until the ball is seen for sure.
    release_gap_ms: float = 12.0
    settle_ms: float = 12.0  # Rest on isolated targets before the press.
    travel_ms: float = 220.0  # Start slower moves this long before arrival.
    late_ms: float = 30.0  # Still press this late, then give the target up.
    again_gap_ms: float = 22.0  # Between an extra press and its neighbours.
    again_ms: float = 160.0  # A note left standing is worth this long.
    ball_wait_ms: float = 160.0  # From the press to the first sight of one.
    ball_gone_ms: float = 60.0  # Frames without it for this long: move on.
    ball_return_ms: float = 200.0  # But take it up again until then.
    ball_guess_ms: float = 90.0  # An older sighting tells no place any more.
    ball_lookahead_ms: float = 30.0
    ball_leave_ms: float = 45.0  # No slider lasts until this close to a note.
    spin_period_ms: float = 130.0
    spin_on_ms: float = 150.0  # After the last sight of a spinner.
    sweep_until_ms: float = 250.0  # With FL, look around until then.
    sweep_period_ms: float = 650.0


@dataclass(frozen=True)
class Aim:
    """Distances in frame pixels."""

    reach: float = 0.7  # Press only this close, in circle radii.
    through_speed_px_ms: float = 1.0  # Pass stream notes instead of stopping.
    stream_gap_ms: float = 140.0
    ball_jump_px: float = 45.0
    ball_slack: float = 0.5  # Trail it by this much, in circle radii.
    spin_radius_px: float = 28.0
    sweep_px: tuple[float, float] = (85.0, 62.0)


class _Ball:
    """A slider ball that may appear where a note was just pressed.

    Its times are those of the frames that show it.
    """

    MEMORY_MS = 45.0  # Longer would cut corners, shorter would shake.
    TURN_PX = 1.5  # Less may be an error of the reading.

    def __init__(self, start_ms: float, spot: complex, expected: bool):
        self.position, self.velocity = spot, 0j
        self.start_ms, self.seen_ms = start_ms, -inf
        self.expected = expected  # The note looked like a slider.
        self.visible = False
        self._sightings = deque([(start_ms, spot)])
        self._corner = spot  # Where it turned last, or began.
        self._bound_for: complex | None = None  # Known after one turn.

    def at(self, moment_ms: float, guess_ms: float) -> complex:
        """Where it is likely to be, from its last place and speed."""
        since = max(self.seen_ms, self.start_ms)
        way = self.velocity * min(max(moment_ms - since, 0.0), guess_ms)
        if self._bound_for is not None:  # It ends or turns there.
            way = shorten(way, abs(self._bound_for - self.position))
        return self.position + way

    def add(self, now_ms: float, spot: complex) -> None:
        step = spot - self.position
        back = (step * self.velocity.conjugate()).real < 0
        if back and abs(step) > self.TURN_PX:  # The slider turned round.
            self.velocity = step / abs(step) * abs(self.velocity)
            self._bound_for, self._corner = self._corner, self.position
            self._sightings.clear()
        self.position, self.seen_ms, self.visible = spot, now_ms, True
        self._sightings.append((now_ms, spot))
        while now_ms - self._sightings[0][0] > self.MEMORY_MS:
            self._sightings.popleft()
        times = np.array([t for t, _ in self._sightings], np.float64)
        spots = np.array([s for _, s in self._sightings])
        if times[-1] - times[0] < 6:  # Too short to tell a speed.
            return
        times -= times.mean()
        slope = times @ (spots - spots.mean()) / (times @ times)
        self.velocity = complex(slope)


class Controller:
    """Call observe() per analysed frame and command() at any higher rate."""

    def __init__(
        self,
        timing: Timing | None = None,
        aim: Aim | None = None,
        limits: MotionLimits | None = None,
        sweeps: bool = False,
    ):
        self.sweeps = sweeps
        self.timing = timing or Timing()
        self.aim = aim or Aim()
        self.motion = Motion(CENTRE, limits)
        self.presses: list[Press] = []
        self.given_up: list[Track] = []
        self._last_ms: float | None = None
        self._radius = 18.0
        self._queue: list[Track] = []
        self._standing: Track | None = None  # Pressed, but still on screen.
        self._pressed: deque[Track] = deque(maxlen=8)
        self._press_until = -inf
        self._press_count = 0
        self._let_go = True  # Of the key, since the latest press.
        self._ball: _Ball | None = None  # Set while a slider may be held.
        self._spinning_until = -inf

    def observe(self, now_ms: float, sight: Sight) -> None:
        """Take in what one frame captured at `now_ms` showed."""
        self._queue, again = [], []
        for track in sight.tracks:
            if not track.done:
                left = track.attempts > 1 and track.due_ms < now_ms
                (again if left else self._queue).append(track)
        self._standing = again[-1] if again else None
        for track in again[:-1]:
            self._finish(track, now_ms)
        self._radius = sight.radius
        if sight.spinning:
            self._spinning_until = now_ms + self.timing.spin_on_ms
        if self._ball is not None:
            self._update_ball(self._ball, now_ms, sight.balls)

    def _update_ball(self, ball: _Ball, now_ms, balls: list[Detection]):
        spots = [complex(b.x, b.y) for b in balls]
        # Next to where it should be by now, or where it was: it may turn.
        guess = ball.at(now_ms, self.timing.ball_guess_ms)
        gaps = [
            min(abs(spot - guess), abs(spot - ball.position)) for spot in spots
        ]
        if gaps and min(gaps) < self.aim.ball_jump_px:
            ball.add(now_ms, spots[gaps.index(min(gaps))])
        elif now_ms - ball.seen_ms > self.timing.ball_gone_ms:
            ball.visible = False

    def command(self, now_ms: float) -> Command:
        elapsed = 0.0 if self._last_ms is None else now_ms - self._last_ms
        self._last_ms = now_ms
        self._press_due_target(now_ms)
        self._press_again(now_ms)
        due = self._due(0, now_ms)
        ball = self._held_ball(now_ms, due)
        # Taking a key up again counts as a press, which hits any note there.
        may_grab = False
        if ball:
            self._follow_ball(ball, now_ms, elapsed)
            may_grab = not self._over_next_note()
        elif now_ms < self._spinning_until and due > 200:
            self._spin(now_ms, elapsed)
            may_grab = True
        elif self.sweeps and due > self.timing.sweep_until_ms:
            self._sweep(now_ms, elapsed)
        elif self._queue:
            self._approach(now_ms, elapsed)
        else:
            self.motion.step(self.motion.position, elapsed, 60)
        # Let go just before the next press so it registers as a new one.
        held = now_ms < self._press_until and due > self.timing.release_gap_ms
        held = held and (may_grab or not self._let_go)
        self._let_go = not held
        spot = self.motion.position
        return Command(spot.real, spot.imag, held, self._press_count)

    def rehearsal(self) -> Controller:
        """Return a copy to try commands on without any effect here."""
        twin = copy(self)
        twin.motion = copy(self.motion)
        twin.presses, twin.given_up = self.presses[-1:], []
        twin._queue = [copy(track) for track in self._queue]
        twin._standing = copy(self._standing)
        twin._pressed = deque(map(copy, self._pressed), self._pressed.maxlen)
        twin._ball = copy(self._ball)  # Only observe() changes its insides.
        return twin

    def rest_until(self, now_ms: float) -> None:
        """Nobody carried out commands until now: the cursor stood still."""
        self.motion.halt()
        self._last_ms = now_ms

    def _due(self, index: int, now_ms: float) -> float:
        """Milliseconds until the queued target must be pressed."""
        if index >= len(self._queue):
            return inf
        return self._queue[index].due_ms - self.timing.lead_ms - now_ms

    def _press_due_target(self, now_ms):
        due = self._due(0, now_ms)
        if due > 0:
            return
        track = self._queue[0]
        if self._within_reach(complex(track.x, track.y)):
            self._press(now_ms, track)
        elif due < -self.timing.late_ms:
            self._finish(track, now_ms)
            self.given_up.append(track)

    def _press_again(self, now_ms: float) -> None:
        """Hit the note that a missed one left standing in a stream.

        A press goes to the earliest note under the cursor. Once a note is
        missed, each press of a tight stream hits the note before the one it
        is meant for, up to the end. One more press puts that right.
        """
        track, timing = self._standing, self.timing
        if track is None:
            return
        since = [t for t in self._pressed if t.due_ms > track.due_ms]
        spots = [complex(t.x, t.y) for t in (track, *since)]
        linked = all(
            abs(b - a) < self._radius for a, b in pairwise(spots)
        ) and self._within_reach(spots[-1])
        late = now_ms - (track.due_ms - timing.lead_ms)
        if not linked or late > timing.again_ms:
            self._standing = None
            self._finish(track, now_ms)
            self.given_up.append(track)
            return
        before = now_ms - self.presses[-1].at_ms if self.presses else inf
        if min(before, self._due(0, now_ms)) < timing.again_gap_ms:
            return
        self._standing = None
        self._press(now_ms, track)
        for other in since:  # They were not hit before, but one is now.
            other.done_ms = track.done_ms

    def _within_reach(self, spot: complex) -> bool:
        gap = abs(self.motion.position - spot)
        return gap <= self.aim.reach * self._radius

    def _finish(self, track, now_ms):
        track.done_ms = now_ms + self.timing.lead_ms  # When it shows.
        self._queue = [t for t in self._queue if not t.done]

    def _press(self, now_ms, track):
        self._finish(track, now_ms)
        if all(track is not other for other in self._pressed):
            self._pressed.append(track)
        self._press_count += 1
        self._let_go = False
        timing = self.timing
        tap = timing.slider_tap_ms if track.is_slider else timing.tap_ms
        self._press_until = now_ms + tap
        spot = self.motion.position
        self.presses.append(
            Press(now_ms, spot.real, spot.imag, track.is_slider)
        )
        # A ball showing up there is better proof of a slider than its head.
        self._ball = _Ball(
            now_ms + timing.lead_ms, complex(track.x, track.y), track.is_slider
        )

    def _held_ball(self, now_ms, due) -> _Ball | None:
        if self._ball is None:
            return None
        ball, timing = self._ball, self.timing
        moment = now_ms + timing.lead_ms
        waiting = moment < ball.start_ms + timing.ball_wait_ms
        returning = moment < ball.seen_ms + timing.ball_return_ms
        if not (waiting or returning) or due <= self._leave_ms():
            self._ball = None
            return None
        unseen = ball.seen_ms == -inf
        return ball if ball.visible or (ball.expected and unseen) else None

    def _leave_ms(self) -> float:
        """How long before the next press the ball must be let go."""
        shortest = self.timing.ball_leave_ms
        if not self._queue:
            return shortest
        spot = complex(self._queue[0].x, self._queue[0].y)
        needed = self.motion.time_to(spot, self.aim.reach * self._radius)
        return max(shortest, needed)

    def _follow_ball(self, ball: _Ball, now_ms, elapsed):
        if now_ms < self._press_until or not self._over_next_note():
            self._press_until = max(self._press_until, now_ms + 5)
        timing = self.timing
        ahead = timing.ball_lookahead_ms
        # What the hands do now shows only `lead_ms` later.
        goal = ball.at(now_ms + timing.lead_ms + ahead, timing.ball_guess_ms)
        # Trailing a little costs nothing, and halves the way if it turns.
        behind = ball.position - goal
        slack = min(abs(behind), self.aim.ball_slack * self._radius)
        if slack:
            goal += behind / abs(behind) * slack
        self.motion.step(goal, elapsed, ahead, ball.velocity)

    def _over_next_note(self) -> bool:
        """Whether a key pressed again would hit the next note instead."""
        return bool(self._queue) and (
            abs(
                self.motion.position
                - complex(self._queue[0].x, self._queue[0].y)
            )
            < self._radius
        )

    def _spin(self, now_ms, elapsed):
        self._press_until = now_ms + 20
        ahead = 20.0
        rate = 2 * pi / self.timing.spin_period_ms
        angle = rate * (now_ms + ahead)
        arm = self.aim.spin_radius_px * complex(cos(angle), sin(angle))
        self.motion.step(CENTRE + arm, elapsed, ahead, 1j * rate * arm)

    def _sweep(self, now_ms, elapsed):
        """Pass the light over the whole field to find the next notes."""
        turn = 2 * pi * now_ms / self.timing.sweep_period_ms
        width, height = self.aim.sweep_px
        # Two speeds that do not match draw a different path every time.
        spot = complex(width * sin(turn), height * sin(1.62 * turn))
        self.motion.step(CENTRE + spot, elapsed, 25)

    def _approach(self, now_ms, elapsed):
        track, due = self._queue[0], self._due(0, now_ms)
        velocity = self._pass_through()
        rest = 0.0 if velocity else self.timing.settle_ms
        arrive = min(max(due - rest, 0.0), self.timing.travel_ms)
        self.motion.step(complex(track.x, track.y), elapsed, arrive, velocity)

    def _pass_through(self) -> complex:
        """Velocity to keep at the next press when another follows quickly."""
        if len(self._queue) < 2 or self._queue[0].is_slider:
            return 0j
        first, second = self._queue[:2]
        gap = second.due_ms - first.due_ms
        if not 0 < gap < self.aim.stream_gap_ms:
            return 0j
        start, since = complex(first.x, first.y), gap
        if self.presses and first.due_ms - self.presses[-1].at_ms < 2 * gap:
            start = complex(self.presses[-1].x, self.presses[-1].y)
            since = second.due_ms - self.presses[-1].at_ms
        velocity = (complex(second.x, second.y) - start) / max(since, gap)
        longest = self.aim.through_speed_px_ms
        return velocity * min(1.0, longest / max(abs(velocity), 1e-9))
