import pytest

from osu_vision.capture.geometry import (
    Display,
    playfield_region,
    relative_region,
)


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


def test_fit_playfield_and_optional_storyboard_shift():
    assert playfield_region((0, 0, 1920, 1080)) == (384, 108, 1536, 972)
    assert playfield_region((0, 0, 1920, 1080), True) == (384, 126, 1536, 990)
    assert playfield_region((0, 0, 600, 1000)) == (60, 320, 540, 680)
