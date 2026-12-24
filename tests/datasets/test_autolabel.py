import numpy as np

from osu_vision.datasets.autolabel import (
    ignore_margin,
    load_recording,
    to_pixels,
    was_small,
)
from osu_vision.datasets.labels import COLUMNS, ROWS
from osu_vision.frame import HEIGHT, WIDTH


def save(directory, frame):
    stamps = np.zeros((1, 3), np.int64)
    np.savez(directory / "frames_0.npz", frames=frame[None], metadata=stamps)


def test_old_recordings_line_up_with_the_wider_frame(tmp_path):
    old = np.zeros((192, 256, 3), np.uint8)
    # Where the old crop showed the middle of the playfield, to half a pixel.
    old[99:101, 127:129] = 255
    save(tmp_path, old)
    frames, _ = load_recording(tmp_path)
    assert was_small(tmp_path)
    assert frames.shape == (1, HEIGHT, WIDTH, 3)
    rows, columns, _ = np.nonzero(frames[0])
    assert np.allclose((columns.mean(), rows.mean()), to_pixels((256, 192)))


def test_new_recordings_stay_as_they_are(tmp_path):
    save(tmp_path, np.full((HEIGHT, WIDTH, 3), 9, np.uint8))
    frames, _ = load_recording(tmp_path)
    assert not was_small(tmp_path)
    assert frames.min() == 9


def test_the_unseen_margin_is_not_judged():
    target, weight = np.ones((2, 4, 3, ROWS, COLUMNS))
    ignore_margin(target, weight)
    assert target[..., 0, 0].max() == weight[..., -1, -1].max() == 0
    assert target[..., ROWS // 2, COLUMNS // 2].min() == 1
    assert weight.mean() == (192 * 256) / (HEIGHT * WIDTH)
