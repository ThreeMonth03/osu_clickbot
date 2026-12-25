import numpy as np
import pytest

from osu_vision.control.motion import Motion


@pytest.mark.parametrize("distance", [20, 60, 120, 220])
@pytest.mark.parametrize("speed", [0.0, -0.6])
def test_time_to_is_enough_to_arrive(distance, speed):
    motion = Motion(0)
    motion.velocity = complex(speed)
    needed = int(np.ceil(motion.time_to(distance, 12)))
    for left in range(needed, 0, -1):
        motion.step(distance, 1.0, left)
    assert abs(motion.position.real - distance) <= 13


@pytest.mark.parametrize("distance", [30, 120, 220])
def test_a_move_without_enough_time_does_not_shoot_past(distance):
    motion = Motion(0)
    farthest = 0.0
    for left in range(30, -60, -1):
        motion.step(distance, 1.0, left)
        farthest = max(farthest, motion.position.real)
    assert farthest <= distance + 6
    assert abs(motion.position.real - distance) < 6


def test_braking_on_one_note_does_not_throw_the_cursor_back():
    motion = Motion(0)
    for left in range(40, 0, -1):  # Far too short, so it arrives braking.
        motion.step(100, 1.0, left)
    arrived = motion.position.real
    positions = []
    for left in range(180, 0, -1):  # The next note is close, and not urgent.
        motion.step(110, 1.0, left)
        positions.append(motion.position.real)
    assert min(positions) > arrived - 5
    assert positions[-1] == pytest.approx(110, abs=1)
