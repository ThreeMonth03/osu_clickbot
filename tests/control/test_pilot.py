import numpy as np
import pytest

from osu_vision.control.controller import Controller
from osu_vision.control.pilot import Outlook, Pilot
from osu_vision.perception.perception import Sight
from osu_vision.perception.tracker import Track

OUTLOOK = Outlook(length_ms=60)
REACTION_MS = 20


def note(x, y, hit_ms):
    return Track(x, y, hit_ms=hit_ms, error_ms=1.0)


def carried_out(pilot, frames, tracks):
    """Merge the schedules as the performer would; return tick -> command."""
    done = {}
    for now in frames:
        schedule = pilot.plan(
            now, lambda: Sight(tracks, [], False), REACTION_MS
        )
        for index, command in enumerate(schedule.commands):
            done[schedule.from_ms + index] = command
    return done


def presses(done):
    ticks = sorted(done)
    pairs = zip([None, *ticks], ticks, strict=False)
    return [
        tick
        for before, tick in pairs
        if done[tick].pressed
        and (
            before is None
            or not done[before].pressed
            or done[before].key != done[tick].key
        )
    ]


def test_a_schedule_starts_after_the_reaction_time_and_covers_gaps():
    pilot = Pilot(Controller(), OUTLOOK)
    schedule = pilot.plan(1000.4, lambda: Sight([], [], False), REACTION_MS)
    assert schedule.from_ms == 1021
    assert len(schedule.commands) == 60


@pytest.mark.parametrize("gap_ms", [6, 17, 45])
def test_each_note_is_pressed_once_however_far_apart_frames_are(gap_ms):
    tracks = [note(100, 90, 300.0), note(130, 90, 420.0)]
    pilot = Pilot(Controller(), OUTLOOK)
    done = carried_out(pilot, np.arange(0.0, 520.0, gap_ms), tracks)
    assert presses(done) == pytest.approx([300, 420], abs=1)
    assert done[300].x == pytest.approx(100, abs=3)


def test_schedules_of_unchanged_notes_agree_with_each_other():
    """Otherwise the cursor would jump whenever a new one takes over."""
    pilot = Pilot(Controller(), OUTLOOK)
    tracks = [note(200, 40, 400.0)]
    first = pilot.plan(100.0, lambda: Sight(tracks, [], False), REACTION_MS)
    second = pilot.plan(110.0, lambda: Sight(tracks, [], False), REACTION_MS)
    shift = second.from_ms - first.from_ms
    for old, new in zip(first.commands[shift:], second.commands, strict=False):
        assert (new.x, new.y) == pytest.approx((old.x, old.y), abs=1e-6)


def test_looking_happens_after_the_presses_already_carried_out():
    track = note(128, 96, 60.0)
    pilot = Pilot(Controller(), OUTLOOK)
    pilot.plan(0.0, lambda: Sight([track], [], False), REACTION_MS)
    assert not track.done  # The rehearsal pressed it, on a copy only.
    seen = []
    pilot.plan(
        50.0,
        lambda: seen.append(track.done) or Sight([], [], False),
        REACTION_MS,
    )
    assert seen == [True]


def test_a_note_in_a_gap_nobody_planned_for_is_not_called_pressed():
    track = note(128, 96, 200.0)
    pilot = Pilot(Controller(), OUTLOOK)
    pilot.plan(0.0, lambda: Sight([track], [], False), REACTION_MS)
    pilot.plan(300.0, lambda: Sight([track], [], False), REACTION_MS)
    assert pilot.controller.presses == []


def test_a_plan_never_goes_back_behind_the_one_before():
    """Those commands count as carried out, and are not planned again."""
    pilot = Pilot(Controller(), OUTLOOK)
    first = pilot.plan(100.0, lambda: Sight([], [], False), 45)
    second = pilot.plan(110.0, lambda: Sight([], [], False), 20)
    assert second.from_ms == first.from_ms
