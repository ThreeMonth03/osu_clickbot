"""Smooth cursor motion with a speed and an acceleration limit.

Every step replans a minimum-jerk path from the current state to the goal, so
the cursor speeds up and slows down like a hand and never jumps. Units are
frame pixels and milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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


def _shorten(vector: np.ndarray, longest: float) -> np.ndarray:
    length = float(np.hypot(*vector))
    return vector if length <= longest else vector * (longest / length)


class Motion:
    """The position, velocity and acceleration of one cursor."""

    def __init__(self, position, limits: MotionLimits | None = None):
        self.position = np.array(position, np.float64)
        self.velocity = np.zeros(2)
        self.acceleration = np.zeros(2)
        self.limits = limits or MotionLimits()

    def halt(self) -> None:
        """Stand still where the cursor is."""
        self.velocity = np.zeros(2)
        self.acceleration = np.zeros(2)

    def time_to(self, goal, close_enough: float = 0.0) -> float:
        """Milliseconds a smooth move there takes within the limits."""
        gap = np.asarray(goal, np.float64) - self.position
        distance = max(0.0, float(np.linalg.norm(gap)) - close_enough)
        limits = self.limits
        by_acceleration = np.sqrt(
            PEAK_ACCELERATION * distance / limits.acceleration_px_ms2
        )
        by_speed = PEAK_SPEED * distance / limits.speed_px_ms
        # The present speed may point the wrong way and must be undone.
        speed = float(np.linalg.norm(self.velocity))
        turning = speed / limits.acceleration_px_ms2
        return max(by_acceleration, by_speed) + turning

    def step(self, goal, elapsed_ms, arrive_in_ms, goal_velocity=(0.0, 0.0)):
        """Advance by `elapsed_ms` towards `goal`, due in `arrive_in_ms`."""
        if elapsed_ms <= 0:
            return
        horizon = max(arrive_in_ms, SHORTEST_PLAN_MS, elapsed_ms)
        wanted = self._planned_velocity(
            np.asarray(goal, np.float64),
            np.asarray(goal_velocity, np.float64),
            horizon,
            elapsed_ms,
        )
        wanted = _shorten(wanted, self._stoppable(goal, goal_velocity))
        change = _shorten(
            wanted - self.velocity,
            self.limits.acceleration_px_ms2 * elapsed_ms,
        )
        previous = self.velocity
        self.velocity = _shorten(previous + change, self.limits.speed_px_ms)
        self.acceleration = (self.velocity - previous) / elapsed_ms
        self.position += (previous + self.velocity) / 2 * elapsed_ms

    def _stoppable(self, goal, goal_velocity) -> float:
        """The fastest speed that still lets the cursor stop at the goal.

        Without it a move that is out of time would shoot past the goal.
        """
        gap = float(np.linalg.norm(goal - self.position))
        braking = BRAKING_SHARE * self.limits.acceleration_px_ms2
        return float(np.hypot(*goal_velocity)) + np.sqrt(2 * braking * gap)

    def _planned_velocity(self, goal, goal_velocity, horizon, elapsed_ms):
        """Return the velocity after one step of the plan.

        The quintic starts at the current position, velocity and acceleration
        and ends at the goal with `goal_velocity` and no acceleration.
        """
        start, speed, bend = self.position, self.velocity, self.acceleration
        # Remaining position, velocity and acceleration errors at the horizon.
        gap = goal - start - speed * horizon - bend * horizon**2 / 2
        speed_gap = goal_velocity - speed - bend * horizon
        third = (
            10 * gap - 4 * speed_gap * horizon - bend * horizon**2 / 2
        ) / (horizon**3)
        fourth = (-15 * gap + 7 * speed_gap * horizon + bend * horizon**2) / (
            horizon**4
        )
        fifth = (6 * gap - 3 * speed_gap * horizon - bend * horizon**2 / 2) / (
            horizon**5
        )
        t = elapsed_ms
        return (
            speed
            + bend * t
            + 3 * third * t**2
            + 4 * fourth * t**3
            + 5 * fifth * t**4
        )
