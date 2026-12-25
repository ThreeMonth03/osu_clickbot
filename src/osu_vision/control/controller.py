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

from osu_vision.control.ball import Ball, Pace
from osu_vision.control.command import Command
from osu_vision.control.echo import Echo
from osu_vision.control.motion import Motion, MotionLimits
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
    # Or find that out while playing, and stay this far away from it.
    finds_lead: bool = False
    shift_ms: float = 0.0
    lead_step_ms: float = 0.05  # Per picture, so that no rhythm breaks.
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
    ball_lookahead_ms: float = 30.0
    ball_leave_ms: float = 45.0  # No slider lasts until this close to a note.
    # The game asks for the last 36 ms only once. The end is never known to the
    # millisecond, so the ball is let go well inside of them.
    tail_early_ms: float = 10.0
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
        self.lead_ms = self.timing.lead_ms
        self._echo = Echo()
        self._last_ms: float | None = None
        self._radius = 18.0
        self._queue: list[Track] = []
        self._standing: Track | None = None  # Pressed, but still on screen.
        self._pressed: deque[Track] = deque(maxlen=8)
        self._press_until = -inf
        self._press_count = 0
        self._let_go = True  # Of the key, since the latest press.
        self._ball: Ball | None = None  # Set while a slider may be held.
        self._pace = Pace()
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
        self._echo.look(now_ms)
        self._find_lead()
        if sight.spinning:
            self._spinning_until = now_ms + self.timing.spin_on_ms
        if self._ball is not None:
            self._update_ball(self._ball, now_ms, sight.balls)

    def _find_lead(self) -> None:
        delay_ms, timing = self._echo.delay_ms, self.timing
        if timing.finds_lead and delay_ms is not None:
            away = delay_ms + timing.shift_ms - self.lead_ms
            step = timing.lead_step_ms
            self.lead_ms += min(max(away, -step), step)

    def _update_ball(self, ball: Ball, now_ms, balls: list[Detection]):
        # Next to where it should be by now, or where it was: it may turn.
        guess = ball.at(now_ms)
        gaps = [
            min(abs(spot - guess), abs(spot - ball.position))
            for spot in (complex(b.x, b.y) for b in balls)
        ]
        if gaps and min(gaps) < self.aim.ball_jump_px:
            ball.add(now_ms, balls[gaps.index(min(gaps))])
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
        twin._echo = Echo()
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
        return self._queue[index].due_ms - self.lead_ms - now_ms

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
        late = now_ms - (track.due_ms - self.lead_ms)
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
        track.done_ms = now_ms + self.lead_ms  # When it shows.
        self._queue = [t for t in self._queue if not t.done]

    def _press(self, now_ms, track):
        self._finish(track, now_ms)
        if track.attempts == 1 and track.hidden_votes <= 0:
            spot = complex(track.x, track.y)
            others = (abs(spot - complex(t.x, t.y)) for t in self._queue)
            if min(others, default=inf) > self._radius:
                self._echo.pressed(track, now_ms)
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
        self._begin_ball(track, now_ms + self.lead_ms)

    def _begin_ball(self, track: Track, start_ms: float) -> None:
        if self._ball is not None:
            self._pace.learn(self._ball)
        slides = track.is_slider
        way = track.way if slides else None
        after = self._queue[0].due_ms - start_ms if self._queue else inf
        speed = self._pace.expect(way, after)
        spot = complex(track.x, track.y)
        self._ball = Ball(start_ms, spot, way, speed, slides)

    def _held_ball(self, now_ms, due) -> Ball | None:
        if self._ball is None:
            return None
        ball, timing = self._ball, self.timing
        moment = now_ms + self.lead_ms
        waiting = moment < ball.start_ms + timing.ball_wait_ms
        returning = moment < ball.seen_ms + timing.ball_return_ms
        if not (waiting or returning) or due <= self._leave_ms(ball, moment):
            self._pace.learn(ball)
            self._ball = None
            return None
        unseen = ball.seen_ms == -inf
        return ball if ball.visible or (ball.expected and unseen) else None

    def _leave_ms(self, ball: Ball, moment: float) -> float:
        """How long before the next press the ball must be let go."""
        shortest = self.timing.ball_leave_ms
        if not self._queue:
            return shortest
        spot = complex(self._queue[0].x, self._queue[0].y)
        close = self.aim.reach * self._radius
        kept_ms = ball.end_ms - self.timing.tail_early_ms
        if moment > kept_ms:
            return self.timing.travel_ms
        if kept_ms < inf:  # Is there time enough after the end?
            after = self._queue[0].due_ms - kept_ms
            hop = Motion(ball.at(kept_ms), self.motion.limits)
            if hop.time_to(spot, close) < after:
                return shortest
        return max(shortest, self.motion.time_to(spot, close))

    def _follow_ball(self, ball: Ball, now_ms, elapsed):
        if now_ms < self._press_until or not self._over_next_note():
            self._press_until = max(self._press_until, now_ms + 5)
        timing = self.timing
        ahead = timing.ball_lookahead_ms
        # What the hands do now shows only `lead_ms` later. Trailing a little
        # costs nothing, and halves the way if the ball turns.
        moment = now_ms + self.lead_ms + ahead
        goal = ball.at(moment, self.aim.ball_slack * self._radius)
        self.motion.step(goal, elapsed, ahead, ball.velocity(moment))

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
