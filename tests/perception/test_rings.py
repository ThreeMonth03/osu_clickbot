import cv2
import numpy as np
import pytest

from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.perception.reading import BIAS_KNOTS, Detection
from osu_vision.perception.rings import (
    ANGLES,
    FADED,
    RADII,
    RING,
    RingEye,
    bin_at,
    listed,
    radius_at,
    unroll,
)

RADIUS = 16.0


def ring_radius(approach):
    return 1 + 2.84 * approach


def ring_image(*rings, radius=RADIUS):
    """Rings in the first colour and note edges in the second."""
    image = np.zeros((HEIGHT, WIDTH, 9), np.uint8)
    for x, y, approach in rings:
        sizes = radius * ring_radius(approach), radius
        for channel, size in enumerate(sizes):
            layer = image[..., channel].copy()
            centre = (16 * x, 16 * y)  # In sixteenths, for true sizes.
            cv2.circle(layer, centre, round(16 * size), 255, 2, shift=4)
            image[..., channel] = layer
    return image


class Reader:
    faded_bias = np.zeros(len(BIAS_KNOTS))


class Brightest(Reader):
    """A reader that calls every bright straight line what its colour says."""

    def __call__(self, pictures):
        line = pictures[..., :3].astype(np.float32).mean(1) / 255
        odds = np.where(line > 0.3, 6 * line, -6.0)
        return odds.transpose(0, 2, 1)


brightest = Brightest()


def head(x, y, approach, **facts):
    return Detection(x, y, 0.9, approach, radius=RADIUS, **facts)


def reread(heads, image, read=brightest):
    return RingEye(read).look(heads, image)


def test_a_ring_becomes_a_straight_line_only_around_its_own_centre():
    image = ring_image((140, 110, 0.5))
    own, beside = unroll(image, [(140, 110), (150, 110)], RADIUS)[..., 0]
    assert own.shape == (ANGLES, RADII)
    column = round(bin_at(ring_radius(0.5)))
    assert (own[:, column - 2 : column + 3].max(1) > 60).all()
    assert (beside[:, column - 2 : column + 3].max(1) > 60).mean() < 0.4


def test_places_near_the_edge_read_darkness_outside_the_picture():
    image = np.full((HEIGHT, WIDTH, 9), 200, np.uint8)
    picture = unroll(image, [(0, 0)], RADIUS)[0]
    outside = picture[ANGLES // 2 : ANGLES // 2 + 8, 5:]
    assert outside.max() == 0


def test_radii_and_bins_are_each_others_inverse():
    for radius in (0.8, 1.0, 3.97):
        assert radius_at(bin_at(radius)) == pytest.approx(radius)


def test_a_ring_between_two_bins_is_read_between_them():
    odds = np.full(RADII, -9.0)
    odds[30:32] = 1.0, 0.99
    ((radius, _),) = listed(odds)
    assert radius_at(30) < radius < radius_at(31)


def test_a_line_right_beside_another_does_not_pull_it_over():
    places = np.array([30.1, 33.3])
    gaps = np.arange(RADII) - places[:, None]
    chance = np.exp(-(gaps**2) / (2 * 0.9**2)).max(0).clip(1e-4, 1 - 1e-4)
    found = [radius for radius, _ in listed(np.log(chance / (1 - chance)))]
    assert found == pytest.approx(list(radius_at(places)), abs=0.002)


def test_notes_that_the_detector_blended_are_told_apart():
    """Two notes on one spot, read once and with an average in between."""
    image = ring_image((140, 110, 0.2), (140, 110, 0.5))
    found = reread([head(140, 110, 0.35)], image)
    readings = sorted(note.approach for note in found)
    assert readings == pytest.approx([0.2, 0.5], abs=0.03)


def test_a_wrong_idea_of_the_size_does_not_shift_the_approach():
    """The detector is a few percent off; the edge of the note is not."""
    image = ring_image((140, 110, 0.4), (60, 100, 0.2))
    heads = [
        Detection(x, y, 0.9, 0.3, radius=0.94 * RADIUS)
        for x, y in ((140, 110), (60, 100))
    ]
    eye = RingEye(brightest)
    for _ in range(30):  # First from this frame alone, then from memory.
        found = eye.look(heads, image)
        readings = sorted(note.approach for note in found)
        assert readings == pytest.approx([0.2, 0.4], abs=0.02)
        sizes = [note.radius for note in found]
        assert sizes == pytest.approx([RADIUS] * 2, rel=0.03)


def test_a_wrong_size_from_the_start_is_given_up():
    """Something small in a menu must not spoil the map that follows."""
    eye = RingEye(brightest)
    small = 0.7 * RADIUS
    menu = ring_image((60, 60, 0.3), radius=small)
    for _ in range(100):
        eye.look([Detection(60, 60, 0.9, 0.3, radius=small)], menu)
    image = ring_image((140, 110, 0.4))
    ((note),) = eye.look([head(140, 110, 0.3)], image)
    assert note.approach == pytest.approx(0.4, abs=0.03)
    assert note.radius == pytest.approx(RADIUS, rel=0.03)


def test_one_ring_asked_for_twice_stays_one_note():
    image = ring_image((140, 110, 0.4))
    twice = [head(140, 110, 0.41), head(141, 110, 0.6)]
    ((note),) = reread(twice, image)
    assert note.approach == pytest.approx(0.4, abs=0.03)


def test_each_ring_goes_to_the_kind_of_note_that_was_read_closest():
    image = ring_image((140, 110, 0.2), (140, 110, 0.6))
    heads = [
        head(140, 110, 0.25, is_slider=True),
        head(140, 110, 0.55, is_slider=False),
    ]
    found = sorted(reread(heads, image), key=lambda note: note.approach)
    assert [note.is_slider for note in found] == [True, False]


def test_notes_for_which_nothing_is_listed_keep_their_first_reading():
    image = ring_image()
    heads = [head(140, 110, 0.4, hidden=True), head(60, 60, 0.3)]
    assert reread(heads, image) == heads


class FadedStack(Reader):
    """A reader that always lists three faded notes and one ring."""

    def __call__(self, pictures):
        odds = np.full((len(pictures), 3, RADII), -6.0)
        for approach in (0.5, 0.75, 0.95):  # The last one is too faint.
            odds[:, FADED, round(bin_at(ring_radius(approach)))] = 5.0
        odds[:, RING, round(bin_at(ring_radius(0.2)))] = 5.0
        return odds


def test_with_hidden_the_faded_notes_of_a_stack_are_told_apart():
    """Rings do not count for notes that have none, and faded ones do."""
    blend = head(140, 110, 0.62, hidden=True)
    found = reread([blend], ring_image(), FadedStack())
    readings = sorted(note.approach for note in found)
    assert readings == pytest.approx([0.5, 0.75], abs=0.01)
    assert all(note.hidden for note in found)
