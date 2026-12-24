import pytest

from osu_vision.control.command import Command, Schedule
from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.play.performer import Performer, Stage


class Hands:
    """Write down what a real pair of hands would have done."""

    def __init__(self):
        self.done = []

    def move(self, x, y):
        self.done.append(("move", x, y))

    def key(self, index, down):
        self.done.append(("key", index, down))

    @property
    def keys(self):
        return [entry[1:] for entry in self.done if entry[0] == "key"]


def schedule(from_ms, keys, x=10.0):
    return Schedule(
        from_ms, [Command(x, 20.0, k is not None, k or 0) for k in keys]
    )


@pytest.fixture
def hands():
    return Hands()


def test_the_cursor_is_there_before_the_key_goes_down(hands):
    performer = Performer(hands)
    performer.take(schedule(100, [None, 1]))
    performer.act(101.2)
    assert hands.done[:2] == [("move", 10.0, 20.0), ("key", 1, True)]
    assert performer.late_ms == [pytest.approx(0.2)]


def test_a_press_between_two_late_turns_is_not_lost(hands):
    performer = Performer(hands)
    performer.take(schedule(100, [None, 0, 0, None, 1, None, None]))
    performer.act(100)
    performer.act(106)
    assert hands.keys == [(0, True), (0, False), (1, True), (1, False)]


def test_a_newer_schedule_takes_over_when_it_begins(hands):
    performer = Performer(hands)
    performer.take(schedule(100, [None] * 9, x=1.0))
    performer.take(schedule(104, [None] * 9, x=2.0))
    performer.act(103)
    assert hands.done[-1] == ("move", 1.0, 20.0)
    performer.act(104)
    assert hands.done[-1] == ("move", 2.0, 20.0)


def test_the_keys_are_let_go_when_the_schedule_runs_out(hands):
    performer = Performer(hands)
    performer.take(schedule(100, [0, 0]))
    performer.act(100)
    performer.act(102)
    assert hands.keys == [(0, True), (0, False)]


def test_after_a_long_pause_old_presses_are_not_made_up_for(hands):
    performer = Performer(hands)
    performer.take(schedule(100, [None, 0, None] + [None] * 57))
    performer.act(150)
    assert hands.keys == []


def test_the_stage_keeps_the_cursor_inside_the_picture():
    stage = Stage((100, 50, 100 + 3 * WIDTH, 50 + 3 * HEIGHT))
    assert stage.place(0, 0) == (101, 51)  # The middle of the first pixel.
    assert stage.place(-50, 900) == (100, 50 + 3 * HEIGHT - 1)
