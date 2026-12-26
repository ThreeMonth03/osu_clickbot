"""What is drawn must look like the game: these sizes were measured there."""

from dataclasses import replace

import numpy as np
import pytest

from osu_vision.datasets.beatmap import CIRCLE, SPINNER, Chart, HitObject
from osu_vision.datasets.scene import Painter, Play, Timeline
from osu_vision.datasets.style import lab_style
from osu_vision.frame import CENTRE_X, CENTRE_Y


def brightness_to_the_right(obj, now, hidden=False):
    """Along a line from the middle of the playfield, in frame pixels."""
    chart = Chart("t", 4, 9, 8, [obj])
    style = lab_style(np.random.default_rng(0), chart)
    dark = np.zeros_like(style.background)
    style = replace(style, background=dark, hidden=hidden)
    timeline = Timeline(chart)
    image = Painter(timeline, now, style, Play(timeline)).paint()
    row, column = round(CENTRE_Y), round(CENTRE_X)
    return image[row, column:].max(1).astype(float), style.radius


def outermost(line):
    """Where the last bright ring of this line stands."""
    last = np.nonzero(line > 0.5 * line.max())[0][-1]
    near = np.arange(max(0, last - 4), min(len(line), last + 5))
    return float((near * line[near]).sum() / line[near].sum())


@pytest.mark.parametrize("left", [0.2, 0.4, 0.6])
def test_approach_rings_are_as_large_as_in_the_game(left):
    note = HitObject(CIRCLE, 256, 192, 1000, 1000)
    line, radius = brightness_to_the_right(note, 1000 - 600 * left)
    assert outermost(line) / radius == pytest.approx(
        0.95 * (1 + 3 * left), abs=0.05
    )


@pytest.mark.parametrize(("done", "size"), [(0.08, 98), (0.48, 58)])
def test_the_ring_of_a_spinner_is_as_large_as_in_the_game(done, size):
    spinner = HitObject(SPINNER, 256, 192, 0, 2000, True)
    line, _ = brightness_to_the_right(spinner, 2000 * done)
    assert outermost(line) == pytest.approx(size, abs=2)


def test_with_hidden_a_spinner_shows_no_ring():
    spinner = HitObject(SPINNER, 256, 192, 0, 2000, True)
    line, _ = brightness_to_the_right(spinner, 500, hidden=True)
    assert outermost(line) < 8


def test_hidden_notes_fade_by_the_rules_of_the_game():
    chart = Chart("t", 4, 9, 5, [HitObject(CIRCLE, 256, 192, 1000, 1000)])
    style = lab_style(np.random.default_rng(0), chart)
    shown = [
        style.alpha_of(left * style.preempt, hidden=True)
        for left in (1.0, 0.8, 0.6, 0.45, 0.3, 0.1)
    ]
    assert shown == pytest.approx([0, 0.5, 1, 0.5, 0, 0])
