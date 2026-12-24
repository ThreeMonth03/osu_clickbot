import numpy as np
import pytest

from osu_vision.capture.geometry import (
    Display,
    playfield_region,
    relative_region,
)
from osu_vision.datasets.autolabel import to_pixels
from osu_vision.play.performer import Stage


def test_secondary_gpu_negative_desktop_origin():
    screens = [
        Display(0, 0, "intel", (0, 0, 1920, 1080)),
        Display(1, 0, "nvidia", (-3840, -500, 0, 1660)),
    ]
    display, rect = relative_region((-3600, -300, -2320, 660), screens)
    assert (display.device_idx, display.output_idx) == (1, 0)
    assert rect == (240, 200, 1520, 1160)


def test_cross_monitor_window_is_rejected():
    screens = [
        Display(0, 0, "left", (0, 0, 1920, 1080)),
        Display(1, 0, "right", (1920, 0, 3840, 1080)),
    ]
    with pytest.raises(ValueError):
        relative_region((1600, 50, 2400, 850), screens)


def test_the_crop_shows_the_playfield_and_its_margin():
    assert playfield_region((0, 0, 1920, 1080)) == (312, 54, 1608, 1062)
    # Even the narrowest window shows the whole crop.
    left, _, right, _ = playfield_region((0, 0, 600, 1000))
    assert 0 <= left < right <= 600


def test_the_corners_of_the_playfield_are_where_the_game_draws_them():
    stage = Stage(playfield_region((0, 0, 1920, 1080)))
    corners = to_pixels([(0, 0), (512, 384)])
    # 2.25 desktop pixels per osu! pixel, 18 below the middle of the screen.
    expected = [(384, 126), (1536, 990)]
    for corner, (x, y) in zip(corners, expected, strict=True):
        assert np.abs(np.subtract(stage.place(*corner), (x, y))).max() <= 1
