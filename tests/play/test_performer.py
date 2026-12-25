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


def schedule(from_ms, held, x=10.0):
    """`held` numbers the press held at each tick, if there is one."""
    commands, made = [], 0
    for press in held:
        made = press or made
        commands.append(Command(x, 20.0, press is not None, made))
    return Schedule(from_ms, commands)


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
    performer.take(schedule(100, [None, 1, 1, None, 2, None, None]))
    performer.act(100)
    performer.act(106)
    assert hands.keys == [(1, True), (1, False), (0, True), (0, False)]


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
    performer.take(schedule(100, [1, 1]))
    performer.act(100)
    performer.act(102)
    assert hands.keys == [(1, True), (1, False)]


def test_after_a_long_pause_old_presses_are_not_made_up_for(hands):
    performer = Performer(hands)
    performer.take(schedule(100, [None, 1, None] + [None] * 57))
    performer.act(150)
    assert hands.keys == []


def key_times(performer, hands, ticks, late):
    """Act tick by tick, with a schedule that comes late; list the changes."""
    arrives_ms, schedule_ = late
    changes = []
    for tick in ticks:
        if tick == arrives_ms:
            performer.take(schedule_)
        before = len(hands.keys)
        performer.act(tick)
        changes += [(tick, *key) for key in hands.keys[before:]]
    return changes


def test_a_late_plan_does_not_repeat_a_press_it_still_has_ahead(hands):
    """The second press would hit the next note of a stream too early."""
    performer = Performer(hands)
    performer.take(schedule(100, [None] * 5 + [1] * 36 + [None] * 19))
    late = schedule(102, [None] * 10 + [1] * 36 + [None] * 14)
    changes = key_times(performer, hands, range(100, 160), (108, late))
    assert changes == [(105, 1, True), (148, 1, False)]


def test_a_press_that_a_late_plan_knows_nothing_of_is_forgotten(hands):
    performer = Performer(hands)
    performer.take(schedule(100, [None] * 5 + [1] * 36 + [None] * 19))
    late = schedule(102, [None] * 50 + [1] * 36)
    changes = key_times(performer, hands, range(100, 160), (108, late))
    assert [tick for tick, _, down in changes if down] == [105, 152]


def test_a_press_that_a_late_plan_has_behind_it_is_made_at_once(hands):
    performer = Performer(hands)
    performer.take(schedule(100, [None] * 15 + [1] * 36 + [None] * 9))
    late = schedule(102, [None] * 5 + [1] * 36 + [None] * 19)
    changes = key_times(performer, hands, range(100, 160), (110, late))
    assert changes == [(110, 1, True), (143, 1, False)]


def test_the_stage_keeps_the_cursor_inside_the_picture():
    stage = Stage((100, 50, 100 + 3 * WIDTH, 50 + 3 * HEIGHT))
    assert stage.place(0, 0) == (101, 51)  # The middle of the first pixel.
    assert stage.place(-50, 900) == (100, 50 + 3 * HEIGHT - 1)
