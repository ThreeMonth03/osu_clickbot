import numpy as np
import pytest

from osu_vision.datasets.beatmap import SLIDER, Chart, HitObject
from osu_vision.datasets.scene import Timeline, label_moment
from osu_vision.datasets.style import lab_style
from osu_vision.frame import ARROW, BODY
from osu_vision.perception.tracing import trace


def bent(*corners):
    """A path through these corners, one point per osu! pixel."""
    parts = [
        np.linspace(start, end, int(np.hypot(*np.subtract(end, start))) + 1)
        for start, end in zip(corners, corners[1:], strict=False)
    ]
    return np.concatenate(parts).astype(np.float32)


def seen(path, now=1000, slides=1, style_seed=0):
    """What a perfect network would answer, and where the path is."""
    slider = HitObject(
        SLIDER, *path[0], 1000, 1000 + 600 * slides, path=path, slides=slides
    )
    chart = Chart("t", 4, 9, 8, [slider])
    style = lab_style(np.random.default_rng(style_seed), chart)
    output = label_moment(Timeline(chart), now, style).target.copy()
    for channel in (BODY, ARROW):
        output[channel] = np.where(output[channel] > 0.6, 6.0, -6.0)
    x, y = style.to_pixels(path).T
    return output, x + 1j * y


@pytest.mark.parametrize(
    "corners",
    [
        [(60, 60), (450, 60)],
        [(60, 60), (300, 60), (300, 300)],
        [(60, 60), (300, 60), (180, 200), (400, 330)],
        [(200, 200), (215, 200)],
        [(200, 200), (248, 200)],  # Its last step is a short one.
    ],
)
def test_a_body_is_followed_to_its_end(corners):
    output, spots = seen(bent(*corners))
    found = trace(output, spots[0], spots[5] - spots[0])
    assert found.whole
    assert abs(found.points[-1] - spots[-1]) < 3
    assert found.turns < 0


def test_a_ball_is_followed_the_way_it_rolls():
    output, spots = seen(bent((60, 60), (450, 60)))
    onward = trace(output, spots[200], spots[210] - spots[200])
    back = trace(output, spots[200], spots[190] - spots[200])
    assert abs(onward.points[-1] - spots[-1]) < 3
    assert abs(back.points[-1] - spots[0]) < 3


def test_an_arrow_shows_at_each_end_that_sends_the_ball_back():
    path = bent((60, 60), (300, 60))
    # Of the turns at 1600 and 2200 ms the first is over, the second is not.
    output, spots = seen(path, now=1700, slides=3)
    back = trace(output, spots[150], spots[140] - spots[150])
    onward = trace(output, spots[150], spots[160] - spots[150])
    assert back.turns > 0 > onward.turns


def test_a_walk_stops_where_nothing_is_seen():
    output, spots = seen(bent((60, 60), (450, 60)))
    output[BODY, :, 60:] = -6.0
    found = trace(output, spots[0], spots[5] - spots[0])
    assert not found.whole
    assert found.points[-1].real < 60 * 2 + 16
