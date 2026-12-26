import numpy as np
import pytest
import torch

from osu_vision.datasets.labels import COLUMNS, ROWS
from osu_vision.frame import CHANNELS, HEAD, HEIGHT, MAPS, WIDTH
from osu_vision.perception.detector import Shape
from osu_vision.training import checkpoint
from osu_vision.training.detector import Settings, Trainer, batches_of
from osu_vision.training.loop import Pace, run

SHAPE = Shape(history=True, widths=(4, 4, 4, 4, 4))
SETTINGS = Settings(
    chunks=4, chunk=8, batch=4, real_per_batch=1, device="cpu", shape=SHAPE
)


def arrays(seed, count=8):
    rng = np.random.default_rng(seed)
    target = np.zeros((count, CHANNELS, ROWS, COLUMNS), np.float16)
    target[:, HEAD, 20, 30] = 1
    return (
        rng.integers(0, 256, (count, HEIGHT, WIDTH, 9), np.uint8),
        target,
        np.ones((count, MAPS.stop, ROWS, COLUMNS), np.uint8),
    )


def learn(trainer, path=None, stop_after=None):
    chunks = (arrays(n) for n in range(trainer.done, SETTINGS.chunks))
    return run(
        trainer,
        batches_of(trainer, chunks, real=arrays(100)),
        examine=lambda: trainer.examine(arrays(200)),
        pace=Pace(SETTINGS.chunks),
        save=lambda: checkpoint.save(path, trainer.state()),
        stopped=lambda: trainer.done == stop_after,
    )


def test_interrupted_run_ends_exactly_like_an_uninterrupted_one(tmp_path):
    whole = Trainer(SETTINGS)
    assert learn(whole)

    path = tmp_path / "run.ckpt"
    assert not learn(Trainer(SETTINGS), path, stop_after=2)
    resumed = Trainer(SETTINGS)
    resumed.restore(checkpoint.load(path))
    assert resumed.done == 2
    assert learn(resumed, path)

    for part in ("model", "average"):
        expected = getattr(whole, part).state_dict()
        actual = getattr(resumed, part).state_dict()
        for name, value in expected.items():
            assert torch.equal(value, actual[name]), name


def test_a_run_cannot_continue_with_other_settings():
    state = Trainer(SETTINGS).state()
    other = Settings(**{**vars(SETTINGS), "chunks": 9})
    with pytest.raises(ValueError, match="other settings"):
        Trainer(other).restore(state)


def test_damaged_newest_checkpoint_falls_back_to_the_one_before(tmp_path):
    path = tmp_path / "run.ckpt"
    assert checkpoint.load(path) is None
    checkpoint.save(path, {"done": 1})
    checkpoint.save(path, {"done": 2})
    assert checkpoint.load(path) == {"done": 2}
    path.write_bytes(path.read_bytes()[:40])  # Power lost while writing.
    assert checkpoint.load(path) == {"done": 1}
    checkpoint.remove(path)
    assert list(tmp_path.iterdir()) == []
