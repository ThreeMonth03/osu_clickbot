import numpy as np
import pytest

from osu_vision.datasets import recordings
from osu_vision.datasets.recordings import (
    KNOWN,
    TRAINED_SHARE,
    UNSEEN_CORRECTION_MS,
    converge,
    mods_of,
)


def test_mods_come_from_the_known_recordings():
    assert mods_of("fhd_4dim_HD") == {"HD"}
    assert mods_of("fhd_another") == set()
    assert mods_of("something_new") == set()


def test_flashlight_and_two_whole_recordings_are_never_trained_on():
    unread = KNOWN.keys() - TRAINED_SHARE.keys()
    assert {"fhd_4dim_FL", "fhd_another", "fhd_my_love_insane_EZ"} <= unread
    assert max(TRAINED_SHARE.values()) < 0.7


def test_without_approach_circles_the_known_correction_is_used(monkeypatch):
    monkeypatch.setattr(recordings, "align", lambda *_: (500.0, 0.8))
    offset, report = converge(None, np.zeros(1), None, unseen=True)
    assert offset == 500 + UNSEEN_CORRECTION_MS
    assert report["approach_rings_used"] == 0


def test_a_poor_cursor_match_is_refused(monkeypatch):
    monkeypatch.setattr(recordings, "align", lambda *_: (500.0, 9.0))
    monkeypatch.setattr(
        recordings, "refine_with_approach", lambda *_: (500.0, 200)
    )
    with pytest.raises(RuntimeError, match="No convergence"):
        converge(None, np.zeros(1), None, unseen=True)
