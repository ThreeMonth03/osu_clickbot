import numpy as np
import pytest

from osu_vision.control.motion import Motion


@pytest.mark.parametrize("distance", [20, 60, 120, 220])
@pytest.mark.parametrize("speed", [0.0, -0.6])
def test_time_to_is_enough_to_arrive(distance, speed):
    motion = Motion((0, 0))
    motion.velocity = np.array([speed, 0.0])
    needed = int(np.ceil(motion.time_to((distance, 0), 12)))
    for left in range(needed, 0, -1):
        motion.step((distance, 0), 1.0, left)
    assert abs(motion.position[0] - distance) <= 13


@pytest.mark.parametrize("distance", [30, 120, 220])
def test_a_move_without_enough_time_does_not_shoot_past(distance):
    motion = Motion((0, 0))
    farthest = 0.0
    for left in range(30, -60, -1):
        motion.step((distance, 0), 1.0, left)
        farthest = max(farthest, motion.position[0])
    assert farthest <= distance + 6
    assert abs(motion.position[0] - distance) < 6
