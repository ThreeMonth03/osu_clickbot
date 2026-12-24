import numpy as np
import pytest

from osu_vision.datasets.beatmap import CIRCLE, SLIDER, Chart, HitObject
from osu_vision.datasets.mods import split_mods, with_mods
from osu_vision.datasets.scene import Play, Timeline, label_moment
from osu_vision.datasets.style import lab_style
from osu_vision.frame import APPROACH, HEAD, HIDDEN


def chart():
    path = np.linspace([100, 50], [200, 50], 20).astype(np.float32)
    slider = HitObject(SLIDER, 100, 50, 3000, 3600, path=path)
    first = HitObject(CIRCLE, 300, 300, 1500, 1500)
    return Chart("t", 4, 9, 8, [first, slider])


@pytest.mark.parametrize(
    ("mods", "preempt_ms", "circle_size"),
    [
        ("", 600, 4),
        ("HR", 450, 5.2),
        ("EZ", 1260, 2),
        ("DT", 400, 4),
        ("HT", 800, 4),
        ("HRDT", 300, 5.2),
        ("EZHT", 1680, 2),
    ],
)
def test_difficulty_follows_the_osu_rules(mods, preempt_ms, circle_size):
    changed = with_mods(chart(), mods)
    assert changed.preempt_ms == pytest.approx(preempt_ms)
    assert changed.circle_size == pytest.approx(circle_size)


def test_speed_mods_move_every_time_and_hr_turns_the_field_over():
    fast = with_mods(chart(), "DT").objects[1]
    assert (fast.start_ms, fast.end_ms) == (2000, 2400)
    turned = with_mods(chart(), "HR").objects[1]
    assert turned.y == 334
    assert turned.path[:, 1] == pytest.approx(334)


@pytest.mark.parametrize("mods", ["HREZ", "DTHT", "XX"])
def test_impossible_mods_are_refused(mods):
    with pytest.raises(ValueError, match="Impossible"):
        split_mods(mods)


def head_at(left, first_visible=False):
    """The label of the first note this share of its time before the hit."""
    target = chart()
    style = lab_style(np.random.default_rng(0), target)
    style = type(style)(**{**vars(style), "hidden": True})
    timeline = Timeline(target)
    play = Play(timeline)
    play.first_visible = first_visible
    now = 1500 - left * target.preempt_ms
    return label_moment(timeline, now, style, play)


def test_hidden_notes_are_labelled_only_while_they_can_be_seen():
    labels = head_at(0.6)
    cell = tuple(np.argwhere(labels.target[HEAD] == 1)[0])
    assert labels.target[APPROACH][cell] == pytest.approx(0.6)
    assert labels.target[HIDDEN][cell] == 1
    gone = head_at(0.2)
    assert gone.target[HEAD].max() == 0
    assert gone.weight.min() == 1  # Claiming a note here is a mistake.
    spared = head_at(0.2, first_visible=True)
    assert spared.target[HEAD].max() == 1
    assert spared.target[HIDDEN].max() == 0


def test_nothing_outside_the_flashlight_is_asked_for():
    labels = head_at(0.6)
    row, column = np.argwhere(labels.target[HEAD] == 1)[0]
    spot = np.array([column * 2, row * 2])
    labels.darken(spot + (5, 0), 60)
    assert labels.target[HEAD].max() == 1
    labels.darken(spot + (90, 0), 60)
    assert labels.target[HEAD].max() == 0
