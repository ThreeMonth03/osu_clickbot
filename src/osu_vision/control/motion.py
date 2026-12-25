"""Smooth cursor motion with a speed and an acceleration limit.

Every step replans a minimum-jerk path from the current state to the goal, so
the cursor speeds up and slows down like a hand and never jumps. Units are
frame pixels and milliseconds. Points and velocities are complex numbers,
x + iy: this runs for every millisecond, and small arrays are ten times slower.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

# Shorter plans than this would ask for accelerations no limit allows.
SHORTEST_PLAN_MS = 8.0
# Of a minimum-jerk move over distance 1 in time 1.
PEAK_ACCELERATION, PEAK_SPEED = 5.77, 1.875
BRAKING_SHARE = 0.8  # Keep some acceleration for corrections.


@dataclass(frozen=True)
class MotionLimits:
    """Limits in frame pixels; one frame pixel is two osu! pixels."""

    speed_px_ms: float = 6.0
    acceleration_px_ms2: float = 0.25


def shorten(vector: complex, longest: float) -> complex:
    """The same direction, but no longer than this."""
    length = abs(vector)
    return vector if length <= longest else vector * (longest / length)


class Motion:
    """The position, velocity and acceleration of one cursor."""

    def __init__(self, position: complex, limits: MotionLimits | None = None):
        self.position = complex(position)
        self.velocity = self.acceleration = 0j
        self.limits = limits or MotionLimits()

    def halt(self) -> None:
        """Stand still where the cursor is."""
        self.velocity = self.acceleration = 0j

    def time_to(self, goal: complex, close_enough: float = 0.0) -> float:
        """Milliseconds a smooth move there takes within the limits."""
        distance = max(0.0, abs(goal - self.position) - close_enough)
        limits = self.limits
        by_acceleration = sqrt(
            PEAK_ACCELERATION * distance / limits.acceleration_px_ms2
        )
        by_speed = PEAK_SPEED * distance / limits.speed_px_ms
        # The present speed may point the wrong way and must be undone.
        turning = abs(self.velocity) / limits.acceleration_px_ms2
        return max(by_acceleration, by_speed) + turning

    def step(
        self,
        goal: complex,
        elapsed_ms: float,
        arrive_in_ms: float,
        goal_velocity: complex = 0j,
    ) -> None:
        """Advance by `elapsed_ms` towards `goal`, due in `arrive_in_ms`."""
        if elapsed_ms <= 0:
            return
        horizon = max(arrive_in_ms, SHORTEST_PLAN_MS, elapsed_ms)
        wanted = self._planned_velocity(
            goal, goal_velocity, horizon, elapsed_ms
        )
        wanted = self._not_away(wanted, goal, goal_velocity)
        wanted = shorten(wanted, self._stoppable(goal, goal_velocity))
        change = shorten(
            wanted - self.velocity,
            self.limits.acceleration_px_ms2 * elapsed_ms,
        )
        previous = self.velocity
        self.velocity = shorten(previous + change, self.limits.speed_px_ms)
        self.acceleration = (self.velocity - previous) / elapsed_ms
        self.position += (previous + self.velocity) / 2 * elapsed_ms

    def _not_away(
        self, wanted: complex, goal: complex, goal_velocity: complex
    ) -> complex:
        """Let go of any plan to speed up away from the goal.

        A plan goes on with the force of the moment. Braking hard on one note
        would throw the cursor far back when the next one is not due for long,
        and catching up from there would need to brake as hard again.
        """
        gap = self.position - goal
        if not gap:
            return wanted
        away = gap / abs(gap)
        speeds = [
            (velocity * away.conjugate()).real
            for velocity in (wanted, self.velocity, goal_velocity)
        ]
        return wanted - away * max(0.0, speeds[0] - max(0.0, *speeds[1:]))

    def _stoppable(self, goal: complex, goal_velocity: complex) -> float:
        """The fastest speed that still lets the cursor stop at the goal.

        Without it a move that is out of time would shoot past the goal.
        """
        gap = abs(goal - self.position)
        braking = BRAKING_SHARE * self.limits.acceleration_px_ms2
        return abs(goal_velocity) + sqrt(2 * braking * gap)

    def _planned_velocity(
        self, goal: complex, goal_velocity: complex, horizon: float, t: float
    ) -> complex:
        """Return the velocity after `t` of the plan.

        The quintic starts at the current position, velocity and acceleration
        and ends at the goal with `goal_velocity` and no acceleration.
        """
        speed, bend = self.velocity, self.acceleration
        # Remaining position and velocity errors at the horizon.
        gap = goal - self.position - speed * horizon - bend * horizon**2 / 2
        speed_gap = (goal_velocity - speed - bend * horizon) * horizon
        curve = bend * horizon**2
        third = (10 * gap - 4 * speed_gap - curve / 2) / horizon**3
        fourth = (-15 * gap + 7 * speed_gap + curve) / horizon**4
        fifth = (6 * gap - 3 * speed_gap - curve / 2) / horizon**5
        return (
            speed
            + bend * t
            + 3 * third * t**2
            + 4 * fourth * t**3
            + 5 * fifth * t**4
        )
