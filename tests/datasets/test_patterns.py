import numpy as np
import pytest

from osu_vision.datasets.beatmap import (
    CIRCLE,
    SLIDER,
    SPINNER,
    Chart,
    HitObject,
)
from osu_vision.datasets.clips import sample_clips
from osu_vision.datasets.patterns import (
    FAMILIES,
    HARD,
    practice_chart,
    with_spinner,
)
from osu_vision.datasets.stacking import stack_heights, stacked
from osu_vision.frame import HEAD, HEIGHT, WIDTH


def gaps(family):
    chart = practice_chart(family, np.random.default_rng(3), 60, HARD)
    times = np.array([o.start_ms for o in chart.objects])
    places = np.array([(o.x, o.y) for o in chart.objects])
    steps = np.hypot(*np.diff(places, axis=0).T)
    return np.diff(times) / chart.beat_ms, steps


@pytest.mark.parametrize("family", FAMILIES)
def test_charts_are_playable_and_repeatable(family):
    first, second = (
        practice_chart(family, np.random.default_rng(8), 30) for _ in range(2)
    )
    assert [vars(o)["start_ms"] for o in first.objects] == [
        vars(o)["start_ms"] for o in second.objects
    ]
    for before, after in zip(first.objects, first.objects[1:], strict=False):
        assert after.start_ms >= before.end_ms - 1e-6
        assert 0 <= after.x <= 512 and 0 <= after.y <= 384


def test_families_differ_the_way_their_names_say():
    jump_beats, jump_steps = gaps("jump")
    stream_beats, stream_steps = gaps("stream")
    assert np.median(jump_beats) >= 0.45
    assert np.median(stream_beats) == pytest.approx(0.25)
    assert np.median(jump_steps) > 3 * np.median(stream_steps)
    tech_beats, _ = gaps("tech")
    assert len(np.unique(tech_beats.round(2))) > len(
        np.unique(stream_beats.round(2))
    )


def test_extreme_sliders_are_very_long_or_very_fast():
    chart = practice_chart("extreme slider", np.random.default_rng(3), 120)
    sliders = [o for o in chart.objects if o.path is not None]
    lasting = np.array([o.end_ms - o.start_ms for o in sliders])
    lengths = [np.hypot(*np.diff(o.path, axis=0).T).sum() for o in sliders]
    slides = np.array([o.slides for o in sliders])
    fast = np.array(lengths) * slides / lasting > 1.1  # osu! pixels per ms
    assert 0.2 < fast.mean() < 0.8
    assert lasting[~fast].min() > 1000


def chart_of(*objects):
    return Chart("t", 4, 9, 8, list(objects))


def test_stacked_circles_fan_out_from_the_last_one():
    notes = [HitObject(CIRCLE, 100, 100, t, t) for t in (0, 100, 200)]
    chart = chart_of(*notes, HitObject(CIRCLE, 300, 300, 300, 300))
    assert stack_heights(chart) == [2, 1, 0, 0]
    shifts = [100 - o.x for o in stacked(chart).objects[:3]]
    assert shifts == pytest.approx([2 * 3.648, 3.648, 0])


def test_notes_on_a_slider_end_go_below_it():
    path = np.linspace([100, 100], [200, 100], 26).astype(np.float32)
    slider = HitObject(SLIDER, 100, 100, 0, 200, path=path)
    circle = HitObject(CIRCLE, 200, 100, 300, 300)
    assert stack_heights(chart_of(slider, circle)) == [0, -1]


def test_notes_far_apart_in_time_do_not_stack():
    notes = [HitObject(CIRCLE, 100, 100, t, t) for t in (0, 2000)]
    assert stack_heights(chart_of(*notes)) == [0, 0]


def test_clips_join_three_frames_and_mostly_show_targets():
    clips = list(sample_clips([], 30, np.random.default_rng(1)))
    assert {clip.pixels.shape for clip in clips} == {(HEIGHT, WIDTH, 9)}
    with_targets = [(c.labels.target[HEAD] == 1).any() for c in clips]
    assert np.mean(with_targets) > 0.6
    moved = [
        not np.array_equal(clip.pixels[..., :3], clip.pixels[..., 6:])
        for clip in clips
    ]
    assert np.mean(moved) > 0.8


def test_a_spinner_takes_the_place_of_the_notes_there():
    rng = np.random.default_rng(3)
    for _ in range(20):
        chart = with_spinner(practice_chart("stream", rng, 8), rng)
        times = [obj.start_ms for obj in chart.objects]
        assert times == sorted(times)
        spinner = next(obj for obj in chart.objects if obj.kind == SPINNER)
        others = [obj for obj in chart.objects if obj.kind != SPINNER]
        assert all(
            obj.end_ms < spinner.start_ms or obj.start_ms > spinner.end_ms
            for obj in others
        )
