import pytest

from osu_vision.datasets.beatmap import CIRCLE, SPINNER, Chart, HitObject
from osu_vision.evaluation.health import Health


def health_of(drain_rate, count=40, spinner=False):
    notes = [
        HitObject(CIRCLE, 1, 1, 400.0 * i, 400.0 * i, new_combo=i % 5 == 0)
        for i in range(count)
    ]
    if spinner:
        notes.append(HitObject(SPINNER, 256, 192, 16000, 19000, True))
    chart = Chart("t", 4, 9, 8, notes, drain_rate=drain_rate)
    return chart, Health(chart)


def run(chart, health, results):
    last = 0.0
    for index, result in enumerate(results):
        obj = chart.objects[index]
        now = obj.end_ms
        health.drain(last, now)
        health.judged(index, result, now)
        last = now


@pytest.mark.parametrize(("hp", "floor"), [(0, 0.99), (5, 0.9), (10, 0.4)])
@pytest.mark.parametrize("spinner", [False, True])
def test_a_perfect_run_just_touches_the_floor(hp, floor, spinner):
    chart, health = health_of(hp, spinner=spinner)
    run(chart, health, [300] * len(chart.objects))
    assert health.lowest == pytest.approx(floor, abs=0.02)
    assert health.failed_ms is None


def test_a_few_misses_in_a_row_are_fatal_only_at_high_hp():
    results = [300] * 10 + [0] * 5 + [300] * 25
    for hp, dies in ((10, True), (3, False)):
        chart, health = health_of(hp)
        run(chart, health, results)
        assert (health.failed_ms is not None) == dies
