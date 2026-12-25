import numpy as np

from osu_vision.frame import CHANNELS, HEIGHT, WIDTH
from osu_vision.perception.perception import Eyes
from osu_vision.play import brain as brain_module
from osu_vision.transport.protocol import Shot

THINK_MS = 12


class Clock:
    """Stands still, except while the network thinks."""

    def __init__(self):
        self.now_ns = 1_000_000_000

    def perf_counter_ns(self):
        return self.now_ns


class SlowNetwork:
    """Sees nothing, and takes its time."""

    lags_ms, approach_bias = (0.0,), np.zeros((2, 10))

    def __init__(self, clock):
        self.clock = clock

    def __call__(self, pixels):
        self.clock.now_ns += THINK_MS * 1_000_000
        return np.zeros((CHANNELS, HEIGHT // 4, WIDTH // 4), np.float32)


def test_plans_begin_no_earlier_than_they_arrive(monkeypatch):
    """A plan that began before it arrived made the hands press twice."""
    clock = Clock()
    monkeypatch.setattr(brain_module, "time", clock)
    brain = brain_module.Brain(Eyes(SlowNetwork(clock)))
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    late = []
    for number in range(12):
        ready_ns = clock.now_ns
        waited_ms = 5 * (number % 5)  # Frames wait for the one before.
        captured_ns = ready_ns - waited_ms * 1_000_000
        schedule = brain.think(Shot(number, captured_ns, ready_ns, frame))
        late.append(clock.now_ns / 1e6 - schedule.from_ms)
    assert max(late[1:]) < 0
    assert brain.pace.allowance_ms < 3 * THINK_MS  # Nor much later.
