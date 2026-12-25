import numpy as np
import pytest

from osu_vision.datasets.beatmap import SLIDER, parse_chart, slider_path

CHART = """osu file format v14
[General]
Mode: 0
[Difficulty]
CircleSize:4
OverallDifficulty:8
ApproachRate:9
SliderMultiplier:1
[TimingPoints]
0,500,4,2,0,60,1,0
1000,-50,4,2,0,60,0,0
[HitObjects]
100,100,500,5,0
100,100,1000,2,0,L|300:100,2,200
256,192,3000,12,0,4000
"""


def test_slider_duration_uses_velocity_and_repeats():
    chart = parse_chart(CHART)
    slider = chart.objects[1]
    assert slider.kind == SLIDER
    # 200 px at 100 px/beat, doubled velocity, 500 ms beats, two passes.
    assert slider.end_ms - slider.start_ms == pytest.approx(1000)
    assert slider.position_at(1500) == pytest.approx([300, 100], abs=1)
    assert slider.position_at(2000) == pytest.approx([100, 100], abs=1)
    assert chart.preempt_ms == pytest.approx(600)


def test_other_modes_are_rejected():
    assert parse_chart(CHART.replace("Mode: 0", "Mode: 1")) is None


@pytest.mark.parametrize(
    "curve", ["L|150:0", "P|50:50|100:0", "B|50:80|100:0|100:0|150:0"]
)
def test_paths_are_evenly_spaced_and_have_requested_length(curve):
    path = slider_path(curve, np.array([0.0, 0.0]), 120)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert path[0] == pytest.approx([0, 0], abs=1e-3)
    assert steps.sum() == pytest.approx(120, rel=0.02)
    assert steps.max() < steps.mean() * 1.2


def test_a_spinner_that_ends_before_it_begins_lasts_no_time():
    text = CHART + "256,192,5000,12,0,4999\n"
    chart = parse_chart(text)
    assert chart.objects[-1].start_ms == chart.objects[-1].end_ms == 5000
