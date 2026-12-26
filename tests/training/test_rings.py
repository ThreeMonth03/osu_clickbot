import numpy as np
import torch

from osu_vision.datasets.labels import Labels
from osu_vision.frame import HEIGHT, WIDTH, ring_radius
from osu_vision.perception.reading import Detection
from osu_vision.perception.ring_network import RingNetwork, TorchRings
from osu_vision.perception.rings import (
    ANGLES,
    EDGE,
    FADED,
    RADII,
    RING,
    RingEye,
    bin_at,
    faded_radius,
)
from osu_vision.training import checkpoint
from osu_vision.training.loop import Pace, batch_of, run
from osu_vision.training.rings import (
    Note,
    Settings,
    Trainer,
    answer,
    calibrate_faded,
    examples,
    mistakes,
    notes_of,
    ring_loss,
)

SETTINGS = Settings(chunks=4, batches=2, device="cpu")


def ring_bin(note, assumed=16.0):
    if note.hidden:  # Whatever the size: there is no ring to measure.
        return round(bin_at(faded_radius(note.approach)))
    return round(bin_at(note.radius * ring_radius(note.approach) / assumed))


def test_notes_come_back_out_of_the_labels_even_from_a_stack():
    labels = Labels(radius=16.0)
    drawn = [(100.4, 80.2, 0.2), (101.9, 81.8, 0.4), (30.0, 40.0, 0.7)]
    for x, y, approach in drawn:
        labels.head((x, y), approach, None)
    labels.head((200.0, 150.0), 0.5, None, True)
    labels.draw_heads()
    *notes, faded = notes_of(labels.target.astype(np.float16))
    assert faded.hidden
    found = sorted((note.x, note.y, note.approach) for note in notes)
    np.testing.assert_allclose(found, sorted(drawn), atol=0.02)
    assert all(abs(note.radius - 16) < 0.05 for note in notes)


def test_only_rings_centred_here_are_wanted():
    here = Note(100, 80, 0.2, 16)
    stacked = Note(101.6, 80, 0.4, 16)  # The next note of the same stack.
    close = Note(103.5, 80, 0.6, 16)
    beside = Note(110, 80, 0.8, 16)
    notes = [here, stacked, close, beside]
    wanted, weight = (part[RING] for part in answer((100, 80), notes, 16))
    assert wanted[ring_bin(here)] > 0.8
    assert wanted[ring_bin(stacked)] > 0.8
    assert weight[ring_bin(close)] == 0  # Hard to say.
    assert wanted[ring_bin(beside)] < 0.01
    assert weight[ring_bin(beside)] == 1


def test_lines_stand_where_a_wrong_size_puts_them():
    """The network can only learn what the picture shows."""
    note = Note(100, 80, 0.5, 16)
    wanted, weight = answer((100, 80), [note], assumed=17)
    assert wanted[RING].argmax() == ring_bin(note, assumed=17)
    assert wanted[EDGE].argmax() == round(bin_at(16 / 17))
    assert weight[EDGE].all()
    beside, counts = answer((100, 92), [note], assumed=17)
    assert not beside.any()
    assert not counts[EDGE].any()  # No note here, so no size to learn.


def test_with_hidden_the_stacked_notes_are_wanted_as_faded_ones():
    notes = [Note(100, 80, a, 16, hidden=True) for a in (0.5, 0.7)]
    wanted, weight = answer((101, 81), notes, assumed=17, faint=True)
    assert not wanted[RING].any()  # And saying otherwise is a mistake.
    assert weight[RING].all()
    for note in notes:  # There is no ring that a wrong size could move.
        assert wanted[FADED, ring_bin(note)] > 0.9
    far = round(bin_at(faded_radius(0.95)))
    assert weight[FADED, far] == 0  # The next note may be fading in.
    _, weight = answer((101, 81), notes, assumed=17, faint=False)
    assert weight[FADED, far] == 1  # And here it may not be made up.


def test_labels_say_where_a_note_is_too_faint():
    labels = Labels(radius=16.0)
    labels.ignore_head((101.0, 81.0))  # They come first in every scene.
    labels.head((100.0, 80.0), 0.5, None, True)
    labels.head((200.0, 80.0), 0.5, None, True)
    labels.draw_heads()
    pixels = np.zeros((1, HEIGHT, WIDTH, 9), np.uint8)
    clip = pixels, [labels.target], [labels.weight]
    _, _, weight = examples(*clip, np.random.default_rng(0))
    far = round(bin_at(faded_radius(0.95)))
    assert sorted(weight[:2, FADED, far]) == [0, 1]


def test_clips_without_any_note_give_no_examples():
    pixels = np.zeros((2, HEIGHT, WIDTH, 9), np.uint8)
    empty = Labels()
    clips = pixels, [empty.target] * 2, [empty.weight] * 2
    parts = examples(*clips, np.random.default_rng(0))
    assert [part.shape for part in parts] == [
        (0, ANGLES, RADII, 9),
        (0, 3, RADII),
        (0, 3, RADII),
    ]


def test_mistakes_count_what_is_missing_and_what_is_made_up():
    notes = [Note(0, 0, 0.3, 16), Note(0, 0, 0.6, 16)]
    wanted, weight = (part[RING] for part in answer((0, 0), notes, 16))
    odds = np.full(RADII, -8.0)
    odds[ring_bin(notes[0])] = 4.0
    odds[5] = 4.0
    assert mistakes(odds, wanted, weight, 2) == (2, 1, 1)
    assert mistakes(np.where(wanted > 0.7, 4, -8), wanted, weight, 2) == (
        2,
        0,
        0,
    )


class Flattening(RingNetwork):
    """Reads every note with HD too close to the middle."""

    def __init__(self, truth):
        super().__init__()
        readings = 0.62 + 0.8 * (np.asarray(truth) - 0.62)
        gaps = np.arange(RADII) - bin_at(faded_radius(readings))[:, None]
        odds = np.full((len(truth), 3, RADII), -9.0, np.float32)
        odds[:, FADED] = np.maximum(4 - gaps**2, -9)
        self.answers = torch.from_numpy(odds)

    def forward(self, x):
        part, self.answers = self.answers[: len(x)], self.answers[len(x) :]
        return part


def test_faded_readings_lose_their_pull_towards_the_middle():
    truth = np.random.default_rng(0).uniform(0.4, 0.87, 900)
    network = Flattening(truth)
    pictures = np.zeros((900, ANGLES, RADII, 9), np.uint8)
    calibrate_faded(network, pictures, truth, "cpu")
    heads = [Detection(60, 60, 0.9, 0.5, hidden=True, radius=16)]
    for approach in (0.5, 0.62, 0.8):
        fresh = Flattening([approach])
        fresh.faded_bias.copy_(network.faded_bias)
        eye = RingEye(TorchRings(fresh, "cpu"))
        ((note),) = eye.look(heads, np.zeros((HEIGHT, WIDTH, 9), np.uint8))
        assert abs(note.approach - approach) < 0.015


def test_the_loss_prefers_the_right_ring():
    wanted, weight = answer((0, 0), [Note(0, 0, 0.3, 16)], 16)
    truth = torch.from_numpy(wanted)[None], torch.from_numpy(weight)[None]
    right = torch.from_numpy(12 * wanted - 6)[None]
    assert ring_loss(right, *truth) < ring_loss(right.roll(9), *truth) / 5


def batches(first):
    for number in range(first, SETTINGS.chunks):
        rng = np.random.default_rng(number)
        pixels = rng.integers(0, 256, (3, HEIGHT, WIDTH, 9), np.uint8)
        labels = Labels(radius=16.0)
        labels.head((100, 80), 0.4, None)
        labels.draw_heads()
        clips = pixels, [labels.target] * 3, [labels.weight] * 3
        parts = examples(*clips, rng)
        yield [batch_of(*parts)] * SETTINGS.batches


def held_out():
    wanted, weight = answer((0, 0), [Note(0, 0, 0.3, 16)], 16)
    pictures = np.zeros((2, ANGLES, RADII, 9), np.uint8)
    return pictures, np.stack([wanted] * 2), np.stack([weight] * 2)


def learn(trainer, path=None, stop_after=None):
    return run(
        trainer,
        batches(trainer.done),
        examine=lambda: trainer.examine(held_out()),
        pace=Pace(SETTINGS.chunks, report_every=1),
        save=lambda: checkpoint.save(path, trainer.state()),
        stopped=lambda: trainer.done == stop_after,
    )


def test_an_interrupted_run_ends_like_an_uninterrupted_one(tmp_path):
    whole = Trainer(SETTINGS)
    assert learn(whole)
    path = tmp_path / "rings.ckpt"
    assert not learn(Trainer(SETTINGS), path, stop_after=2)
    resumed = Trainer(SETTINGS)
    resumed.restore(checkpoint.load(path))
    assert learn(resumed)
    expected = whole.trained().state_dict()
    for name, value in resumed.trained().state_dict().items():
        assert torch.equal(value, expected[name]), name
