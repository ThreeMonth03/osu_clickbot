"""How a ball is followed when some readings of its way are poor."""

import pytest

from osu_vision.control.ball import Ball, Line
from osu_vision.perception.reading import Detection, Way

SPEED = 0.5  # Pixels per millisecond.
FRAME_MS = 20
ENDS, TURNS = -4.0, 4.0


def straight(length, turns=ENDS, whole=True):
    steps = [min(reach, length) for reach in (10, 40, 200)]
    return Way(tuple(complex(step) for step in steps), turns, whole)


def roll(ball, frames, way_at, begins=0.0, direction=1):
    """Let it see so many frames of a ball that begins at this place."""
    for number in range(1, frames + 1):
        now = ball.start_ms + number * FRAME_MS
        spot = begins + direction * SPEED * now
        way = way_at(spot)
        ball.add(now, Detection(spot, 0.0, 1.0, way=way))
    return ball


def test_a_broken_reading_does_not_replace_a_whole_one():
    """With HD the slider has faded when its ball sets off."""
    ball = Ball(0, 0j, straight(60), SPEED)
    roll(ball, 3, lambda spot: straight(12, whole=False))
    assert ball.end_ms == pytest.approx(60 / SPEED, abs=3)
    assert ball.at(1000) == pytest.approx(60, abs=0.5)


def test_a_way_that_the_ball_leaves_is_dropped():
    ball = Ball(0, 0j, Way((10j, 40j, 60j), ENDS, True), SPEED)
    roll(ball, 2, lambda spot: straight(60 - spot, whole=False))
    assert ball.at(1000) == pytest.approx(60, abs=0.5)


def test_nobody_leaves_early_when_the_ball_might_turn():
    ball = Ball(0, 0j, straight(60, turns=-0.3), SPEED)
    roll(ball, 3, lambda spot: straight(60 - spot, turns=-0.3))
    assert ball.end_ms == float("inf")


def test_an_end_that_nobody_saw_is_not_trusted():
    ball = Ball(0, 0j, straight(60, whole=False), SPEED)
    roll(ball, 3, lambda spot: straight(60 - spot, whole=False))
    assert ball.end_ms == float("inf")


def test_a_ball_that_turned_goes_back_the_way_it_came():
    ball = Ball(0, 0j, straight(60, TURNS), SPEED)
    roll(ball, 5, lambda spot: straight(60 - spot, TURNS))
    # Seen again on the way back, with a reading that knows nothing.
    ball.add(150, Detection(45, 0.0, 1.0, way=straight(8, whole=False)))
    assert ball.speed == pytest.approx(SPEED, abs=0.03)
    assert ball.at(200) == pytest.approx(20, abs=3)


@pytest.mark.parametrize(
    ("spot", "left", "off"),
    [(4 + 3j, 16, 3), (10 + 4j, 6, 0), (-5 + 0j, 20, 5)],
)
def test_the_rest_of_a_way_begins_beside_the_ball(spot, left, off):
    line, beside = Line.through([0j, 10 + 0j, 10 + 10j]).after(spot)
    assert (line.length, beside) == pytest.approx((left, off))


def test_a_way_of_one_point_has_no_rest():
    line, beside = Line.through([5 + 0j]).after(8 + 4j)
    assert (line.length, beside) == pytest.approx((0, 5))
