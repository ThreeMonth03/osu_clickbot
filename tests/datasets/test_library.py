import hashlib
import re

import numpy as np
import pytest

from osu_vision.datasets import library

CHART = b"""osu file format v14

[Difficulty]
CircleSize:4
ApproachRate:9

[TimingPoints]
0,500,4,2,0,50,1,0

[HitObjects]
100,100,1000,1,0
"""


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    """One listed chart, and nothing downloaded yet."""
    monkeypatch.setattr(library, "CHARTS", tmp_path)
    monkeypatch.setattr(library, "PAUSE_S", 0)
    entry = library.Entry(1, hashlib.md5(CHART).hexdigest(), 5.0, "one")
    monkeypatch.setattr(library, "entries", lambda part: (entry,))
    return entry


def song(entry):
    """The bare title: another version of a song gives its rhythm away too."""
    title = entry.name.rsplit(" [", 1)[0].lower().split(" - ", 1)[1]
    return re.sub(r"\(.*?\)|feat\..*|ft\..*|-.*version.*|\W", "", title)


def test_no_song_is_both_trained_on_and_examined():
    trained, goal = (
        set(map(song, library.entries(part))) for part in ("train", "goal")
    )
    examined = {
        song(entry)
        for part in (library.EXAM, library.WORLD_CUP)
        for entry in library.entries(part)
    }
    assert trained and examined and goal
    assert not trained & examined
    assert not trained & goal
    assert not examined & goal


@pytest.mark.usefixtures("shelf")
def test_a_listed_chart_is_saved_and_then_read(monkeypatch):
    monkeypatch.setattr(library, "_download", lambda entry: CHART)
    assert [outcome for _, outcome in library.fetch(("exam",))] == ["ok"]
    assert list(library.fetch(("exam",))) == []  # Nothing left to do.
    (chart,) = library.draw("exam", 3, np.random.default_rng(0))
    assert chart.objects[0].start_ms == 1000


def test_a_chart_that_was_changed_is_refused(shelf, monkeypatch):
    monkeypatch.setattr(library, "_download", lambda entry: CHART + b"x")
    ((_, outcome),) = library.fetch(("exam",))
    assert "checksum" in outcome
    assert not shelf.path.exists()


def test_a_missing_chart_says_how_to_get_it(shelf):
    with pytest.raises(FileNotFoundError, match="`charts` command"):
        library.read(shelf)
