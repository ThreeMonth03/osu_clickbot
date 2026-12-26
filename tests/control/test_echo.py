import numpy as np
import pytest

from osu_vision.control.controller import Controller, Timing
from osu_vision.control.echo import FLASH_MS, Echo
from osu_vision.perception.perception import Sight
from osu_vision.perception.tracker import Track

FRAME_MS = 22


def watch(echo, delay_ms, presses, misread=0.0, seed=0):
    """Notes that leave the picture this long after their key press."""
    rng = np.random.default_rng(seed)
    for number in range(presses):
        note, at_ms = Track(0, 0), 1000.0 * number
        echo.pressed(note, at_ms)
        gone_ms = delay_ms + FLASH_MS
        gone_ms += (rng.random() < misread) * rng.uniform(20, 200)
        first = at_ms + rng.uniform(0, FRAME_MS)
        for now in np.arange(first, at_ms + 400, FRAME_MS):
            if now - at_ms < gone_ms:
                note.last_seen_ms = now
            echo.look(now)


@pytest.mark.parametrize("delay_ms", [8, 17, 31])
def test_the_delay_is_told_from_when_notes_vanish(delay_ms):
    echo = Echo()
    watch(echo, delay_ms, presses=60, misread=0.2)
    assert echo.delay_ms == pytest.approx(delay_ms, abs=3)


def test_a_few_presses_tell_nothing():
    echo = Echo()
    watch(echo, 17, presses=10)
    assert echo.delay_ms is None


@pytest.mark.parametrize(
    ("begins_ms", "shift_ms"), [(0, 0), (40, 0), (20, -5)]
)
def test_the_controller_comes_to_press_on_time(begins_ms, shift_ms):
    """Whatever it begins with, and as far off as the operator wants."""
    delay_ms = 17
    controller = Controller(
        Timing(lead_ms=begins_ms, finds_lead=True, shift_ms=shift_ms)
    )
    notes = [
        Track(60 + 120 * (i % 2), 80, slider_votes=-1, hit_ms=500 + 300 * i)
        for i in range(60)
    ]
    for now in range(notes[-1].hit_ms):
        if now % FRAME_MS == 0:
            for note in notes:
                pressed = [
                    press.at_ms
                    for press in controller.presses
                    if abs(press.at_ms - note.hit_ms) < 100
                ]
                if not pressed or now < pressed[0] + delay_ms + FLASH_MS:
                    note.last_seen_ms = now
            coming = [n for n in notes if abs(n.hit_ms - now) < 600]
            controller.observe(now, Sight(coming, [], False))
        controller.command(now)
    late_ms = controller.presses[-1].at_ms - notes[-1].hit_ms
    assert late_ms == pytest.approx(-delay_ms - shift_ms, abs=3)
