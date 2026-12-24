import numpy as np

from osu_vision.perception.history import FrameHistory, stack_history


def frame(value):
    return np.full((2, 2, 3), value, np.uint8)


def test_older_frames_are_the_nearest_to_each_lag():
    history = FrameHistory((0.0, 33.0, 83.0))
    for number in range(20):
        joined = history.add(number * 10.0, frame(number))
    # At 190 ms the wanted times are 190, 157 and 107 ms.
    assert joined[0, 0, ::3].tolist() == [19, 16, 11]


def test_a_fresh_stream_repeats_its_first_frame():
    joined = stack_history([frame(7)], [0.0], (0.0, 33.0))
    assert joined.shape == (1, 2, 2, 6)
    assert (joined == 7).all()
