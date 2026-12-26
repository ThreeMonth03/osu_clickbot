import numpy as np
import torch

from osu_vision.datasets.autolabel import to_pixels
from osu_vision.datasets.beatmap import CIRCLE, SLIDER, Chart, HitObject
from osu_vision.datasets.labels import COLUMNS, ROWS
from osu_vision.datasets.scene import Play, Timeline, label_moment
from osu_vision.datasets.style import lab_style
from osu_vision.frame import (
    BODY,
    CHANNELS,
    HEAD,
    HEIGHT,
    MAPS,
    PEAKS,
    WIDTH,
)
from osu_vision.perception.detector import (
    ObjectDetector,
    Shape,
    detector_loss,
)
from osu_vision.perception.reading import MOST_PEAKS, decode


def labels_of(objects, now, gone_ms=None):
    chart = Chart("t", 4, 9, 8, objects)
    timeline = Timeline(chart)
    play = Play(timeline)
    if gone_ms is not None:
        play.gone_ms[:] = gone_ms
    style = lab_style(np.random.default_rng(0), chart)
    return label_moment(timeline, now, style, play)


def decoded(labels):
    output = labels.target.copy()
    output[PEAKS] = np.where(labels.target[PEAKS] == 1, 6.0, -6.0)
    output[BODY] = np.where(labels.target[BODY] == 1, 6.0, -6.0)
    return decode(output)


def test_labels_decode_back_to_object_positions_and_progress():
    path = np.linspace([300, 300], [400, 300], 20).astype(np.float32)
    objects = [
        HitObject(SLIDER, 300, 300, 900, 1300, path=path),
        HitObject(CIRCLE, 101, 203, 1300, 1300),
    ]
    heads, balls, spinning = decoded(labels_of(objects, 1000))
    assert len(heads) == len(balls) == 1 and not spinning
    assert np.allclose(
        (heads[0].x, heads[0].y), to_pixels((101, 203)), atol=0.01
    )
    assert np.isclose(heads[0].approach, 0.5)
    assert np.allclose((balls[0].x, balls[0].y), to_pixels((325, 300)), atol=2)


def test_the_way_of_a_slider_is_read_from_its_head_and_its_ball():
    path = np.linspace([100, 200], [200, 200], 26).astype(np.float32)
    objects = [
        HitObject(SLIDER, 100, 200, 1100, 1500, path=path, slides=2),
        HitObject(CIRCLE, 400, 200, 1300, 1300),
    ]
    (first, other), _, _ = decoded(labels_of(objects, 1000))
    assert other.way is None
    # The path is 50 frame pixels long.
    assert first.way.whole and first.way.turns > 0
    assert abs(first.way.steps[-1] - 50) < 1
    _, (ball,), _ = decoded(labels_of(objects, 1400))  # Half the way back.
    assert ball.way.whole and ball.way.turns < 0
    assert abs(ball.way.steps[-1] + 25) < 1.5


def test_without_a_body_the_guess_of_the_network_counts():
    path = np.linspace([100, 200], [160, 200], 26).astype(np.float32)
    slider = HitObject(SLIDER, 100, 200, 1100, 1500, path=path)
    labels = labels_of([slider], 1000)
    labels.target[BODY] = 0
    (head,), _, _ = decoded(labels)
    assert not head.way.whole
    assert abs(head.way.steps[-1] - 30) < 0.1


def test_every_note_of_a_stack_is_labelled_at_its_place():
    """Hidden ones vanish before the note above them is hit."""
    objects = [
        HitObject(CIRCLE, 200 + 3.6 * i, 200 + 3.6 * i, t, t)
        for i, t in enumerate((1100, 1200, 1300))
    ]
    heads, _, _ = decoded(labels_of(objects, 1000))
    heads.sort(key=lambda head: head.approach)
    assert [round(head.approach * 600) for head in heads] == [100, 200, 300]
    steps = np.diff([(head.x, head.y) for head in heads], axis=0)
    assert np.allclose(steps, 1.8, atol=0.05)


def test_stacked_notes_count_more_than_lone_ones():
    objects = [
        HitObject(CIRCLE, x, 200, t, t)
        for x, t in ((100, 1100), (400, 1200), (403, 1300))
    ]
    labels = labels_of(objects, 1000)
    peaks = labels.target[HEAD] == 1
    assert sorted(labels.weight[HEAD][peaks]) == [1, 4, 4]


def test_the_notes_of_a_tight_stream_have_peaks_of_their_own():
    """Wide peaks ran together, and the network took three notes for two."""
    objects = [
        HitObject(CIRCLE, 200 + 10 * i, 200, 1100 + 60 * i, 1100 + 60 * i)
        for i in range(5)
    ]
    heat = labels_of(objects, 1000).target[HEAD]
    row = heat[np.argmax(heat.max(1))]
    first, last = np.flatnonzero(row == 1)[[0, -1]]
    inside = row[first : last + 1]
    assert (inside == 1).sum() == 5
    assert inside[inside < 1].max() < 0.75


def test_notes_in_exactly_one_place_are_told_apart():
    objects = [HitObject(CIRCLE, 200, 200, t, t) for t in (1100, 1400)]
    heads, _, _ = decoded(labels_of(objects, 1000))
    assert len(heads) == 2
    assert abs(heads[0].x - heads[1].x) < 0.05


def test_a_note_that_was_not_hit_stays_a_target_at_zero():
    note = [HitObject(CIRCLE, 200, 200, 1000, 1000)]
    waiting, _, _ = decoded(labels_of(note, 1050, gone_ms=1100))
    assert [head.approach for head in waiting] == [0]
    assert decoded(labels_of(note, 1050, gone_ms=1000))[0] == []


def test_loss_ignores_masked_cells():
    shape = (1, CHANNELS, ROWS, COLUMNS)
    target, weight = (
        torch.zeros(shape),
        torch.ones(1, MAPS.stop, ROWS, COLUMNS),
    )
    output = torch.full(shape, -8.0)
    output[0, HEAD, 10, 10] = 5.0
    penalised = detector_loss(output, target, weight)
    weight[0, HEAD, 10, 10] = 0
    assert detector_loss(output, target, weight) < penalised * 0.1


def test_network_output_matches_the_labels():
    for shape in (Shape(), Shape(history=False)):
        frames = torch.zeros(1, 3 * len(shape.lags_ms), HEIGHT, WIDTH)
        output = ObjectDetector(shape)(frames)
        assert output.shape == (1, CHANNELS, ROWS, COLUMNS)


def test_a_screen_full_of_false_peaks_stays_bounded():
    noise = np.random.default_rng(0).normal(0, 3, (CHANNELS, ROWS, COLUMNS))
    heads, balls, _ = decode(noise.astype(np.float32))
    assert len(heads) == len(balls) == MOST_PEAKS
    assert min(head.score for head in heads) > 0.9


def test_a_faint_note_does_not_silence_the_one_beside_it():
    objects = [
        HitObject(CIRCLE, 200, 200, 1100, 1100),
        HitObject(CIRCLE, 204, 204, 1590, 1590),  # Only just appearing.
    ]
    labels = labels_of(objects, 1000)
    row, column = np.argwhere(labels.target[HEAD] == 1)[0]
    assert labels.weight[HEAD, row, column] == 1
    assert (labels.weight[HEAD] == 0).any()
