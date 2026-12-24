import numpy as np
import pytest

from osu_vision.capture.geometry import centred
from osu_vision.capture.reader import LatestFrame
from osu_vision.capture.session import Session
from osu_vision.frame import HEIGHT, WIDTH


class Window:
    """Reports a problem from the given guard check onwards."""

    def __init__(self, fails_at=10**9):
        self.checks, self.fails_at = 0, fails_at

    def problem(self):
        self.checks += 1
        return "game_lost_foreground" if self.checks >= self.fails_at else None


class Asker:
    def __init__(self):
        self.asked = []

    def ask(self, shot):
        self.asked.append(shot)
        return {"seq": shot.seq, "action_applied": False}


class Ears:
    """Hands out one onset per call."""

    def take(self):
        return [(5, 0.5)]


class Pairs(LatestFrame):
    """Hands out prepared frames; the last one stays on screen."""

    def __init__(self, stamps):
        self.stamps = list(stamps)

    def newer_than(self, stamp):
        if not self.stamps:
            return None
        return np.zeros((864, 1152, 3), np.uint8), self.stamps.pop(0)


def test_session_reports_every_processed_frame():
    asker = Asker()
    session = Session(Window(), asker, Ears())
    session.run(Pairs([0.001, 0.009, 0.018]), 0.2)
    result = session.result
    assert [shot.seq for shot in asker.asked] == [0, 1, 2]
    assert asker.asked[0].frame.shape == (HEIGHT, WIDTH, 3)
    assert asker.asked[0].sounds["at_ns"].tolist() == [5]
    assert result.sounds == 3
    assert (result.frames, result.identical_pixel_frames) == (3, 2)
    assert result.source_interval_ms == pytest.approx([8, 9])
    assert (result.stop_reason, result.error) == ("duration", None)


def test_frame_taken_while_the_window_changed_is_never_sent():
    # Check 1 passes before the frame is read; check 2 comes after it.
    asker = Asker()
    session = Session(Window(fails_at=2), asker)
    session.run(Pairs([0.001]), 1)
    assert asker.asked == []
    assert session.result.stop_reason == "window_changed_during_capture"


def test_clock_running_backwards_stops_the_session():
    session = Session(Window(), Asker())
    session.run(Pairs([0.02, 0.01]), 1)
    assert session.result.stop_reason == "error"
    assert "regressed" in session.result.error


def test_centred_box_keeps_the_middle():
    assert centred((100, 100, 500, 400), 256, 192) == (172, 154, 428, 346)
