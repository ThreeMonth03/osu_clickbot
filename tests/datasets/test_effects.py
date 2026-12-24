"""The timings below were read off full-screen recordings of the real game."""

from dataclasses import replace

import numpy as np
import pytest

from osu_vision.datasets import effects
from osu_vision.datasets.beatmap import CIRCLE, SLIDER, Chart, HitObject
from osu_vision.datasets.scene import Painter, Play, Timeline
from osu_vision.datasets.style import lab_style

PATH = np.stack([np.linspace(100, 300, 41), np.full(41, 200.0)], 1)


def slider(start=1000, end=1400, slides=1):
    return HitObject(SLIDER, 100, 200, start, end, True, PATH, slides)


def painted(objects, now, **changes):
    chart = Chart("t", 4, 9, 8, objects)
    style = lab_style(np.random.default_rng(0), chart)
    style = replace(style, background=0 * style.background, **changes)
    timeline = Timeline(chart)
    image = Painter(timeline, now, style, Play(timeline)).paint()
    return image.max(2), style


@pytest.mark.parametrize(
    ("elapsed", "brightness"), [(425, 1.0), (825, 0.58), (1125, 0.28)]
)
def test_the_light_of_a_hit_fades_like_the_real_one(elapsed, brightness):
    assert effects.light(elapsed)[1] == pytest.approx(brightness, abs=0.03)


def test_notes_brighten_once_they_can_be_hit():
    assert effects.dim(450) == pytest.approx(0.765, abs=0.001)
    assert effects.dim(350) == pytest.approx(0.88, abs=0.01)
    assert effects.dim(250) == 1


def test_a_slider_grows_in_and_is_eaten_up_by_its_ball():
    once, twice = slider(), slider(slides=2)
    assert effects.snaked(once, 500, 600) == (0.0, pytest.approx(0.5))
    assert effects.snaked(once, 900, 600) == (0.0, 1.0)
    assert effects.snaked(once, 1300, 600) == (pytest.approx(0.75), 1.0)
    # On the way back the end disappears first.
    assert effects.snaked(twice, 1100, 600) == (0.0, 1.0)
    assert effects.snaked(twice, 1300, 600) == (0.0, pytest.approx(0.5))


def test_follow_points_lead_to_the_next_note_and_vanish():
    first = HitObject(CIRCLE, 100, 200, 1000, 1000)
    second = HitObject(CIRCLE, 300, 200, 1400, 1400)
    _, style = painted([first, second], 0)
    dots = effects.follow_points(first, second, 1000, style)
    columns = [float(spot[0]) for spot, _ in dots]
    assert columns == sorted(columns)
    assert 100 < columns[0] < columns[-1] < 300
    assert not effects.follow_points(first, second, 2000, style)


def test_double_time_fades_faster():
    note = [HitObject(CIRCLE, 256, 192, 1000, 1000, True)]
    slow, style = painted(note, 1900)
    fast, _ = painted(note, 1900, rate=1.5)
    column, row = style.to_pixels((256, 192)).round().astype(int)
    reach = slice(column - 25, column + 25)
    assert slow[row, reach].max() > 2 * fast[row, reach].max()


def test_the_outlines_of_stacked_notes_stay_apart():
    """Thick lines once merged them, and the detector never saw stacks."""
    notes = [
        HitObject(CIRCLE, 256 - 7 * i, 192 - 7 * i, 1000 + i, 1000 + i, i == 0)
        for i in range(3)
    ]
    image, style = painted(notes, 850)
    centre = style.to_pixels((256, 192))
    steps = np.arange(10, 30, 0.5) / np.sqrt(2)
    spots = np.round(centre[:, None] - steps).astype(int)
    line = image[spots[1], spots[0]].astype(int)
    peaks = (line[1:-1] >= line[:-2]) & (line[1:-1] > line[2:])
    assert (peaks & (line[1:-1] > 150)).sum() >= 3
