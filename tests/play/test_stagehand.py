import time

import numpy as np
import pytest

from osu_vision.control.command import Command, Schedule
from osu_vision.play.performer import Performer
from osu_vision.play.script import read_schedule, write_schedule
from osu_vision.play.stagehand import Guard, Prompter, Stagehand
from osu_vision.transport.protocol import Shot


class Target:
    def __init__(self):
        self.trouble = None

    def problem(self):
        return self.trouble


class Hands:
    def __init__(self, fails=False):
        self.down, self.fails = set(), fails

    def move(self, x, y):
        if self.fails:
            raise OSError("Windows refused the input")

    def key(self, index, down):
        (self.down.add if down else self.down.discard)(index)


def held_now():
    """A schedule that holds a key from now on for five seconds."""
    now = int(time.perf_counter_ns() / 1e6)
    return Schedule(now, [Command(1, 2, True, 0)] * 5000)


def wait_for(condition):
    deadline = time.perf_counter() + 2
    while not condition() and time.perf_counter() < deadline:
        time.sleep(0.002)
    assert condition()


@pytest.mark.parametrize("reason", ["game_lost_foreground", "stop_key"])
def test_every_reason_to_stop_lets_go_of_the_keys(reason):
    target, hands, wanted = Target(), Hands(), []
    guard = Guard(target, lambda: bool(wanted))
    performer = Performer(hands)
    with Stagehand(performer, guard):
        performer.take(held_now())
        wait_for(lambda: hands.down == {0})
        if reason == "stop_key":
            wanted.append(True)
        else:
            target.trouble = reason
        wait_for(lambda: hands.down == set())
        performer.take(held_now())  # Nothing starts it again.
        time.sleep(0.02)
        assert hands.down == set()
    target.trouble = None
    wanted.clear()
    assert guard.problem() == reason


def test_the_end_of_the_run_lets_go_of_the_keys():
    hands = Hands()
    performer = Performer(hands)
    with Stagehand(performer, Guard(Target(), lambda: False)) as stagehand:
        performer.take(held_now())
        wait_for(lambda: hands.down == {0})
    assert hands.down == set()
    assert stagehand.report()["presses"] == 1


def test_a_refused_input_ends_up_in_the_report():
    performer = Performer(Hands(fails=True))
    with Stagehand(performer, Guard(Target(), lambda: False)) as stagehand:
        performer.take(held_now())
        wait_for(lambda: stagehand.error)
    assert "refused" in stagehand.report()["input_error"]


def test_the_answer_reaches_the_performer_unchanged():
    planned = Schedule(
        7, [Command(1.25, 2.5, True, 1), Command(3, 4, False, 0)]
    )

    class Asker:
        def ask(self, shot):
            return {"seq": shot.seq, **write_schedule(planned)}

    class Listener:
        def take(self, schedule):
            self.schedule = schedule

    listener = Listener()
    shot = Shot(3, 1, 2, np.zeros((2, 2, 3), np.uint8))
    Prompter(Asker(), listener).ask(shot)
    assert listener.schedule == planned


def test_a_schedule_with_an_unknown_key_is_refused():
    reply = {"from_ms": 0, "x": [1], "y": [1], "key": [2]}
    with pytest.raises(ValueError, match="Unknown key"):
        read_schedule(reply)
