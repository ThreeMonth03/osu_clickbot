"""The choice between graphics card and processor, with a made-up runtime.

The real one is only installed under Windows.
"""

import importlib
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

CARD, PROCESSOR = "DmlExecutionProvider", "CPUExecutionProvider"


class Runtime:
    """Answers with the first byte of each picture, after a while."""

    def __init__(self, took_ms, broken=()):
        self.took_ms, self.broken, self.asked = took_ms, broken, []
        runtime = self

        class SessionOptions:
            size = None

            def add_free_dimension_override_by_name(self, _name, size):
                self.size = size

        class InferenceSession:
            def __init__(self, _path, options, providers):
                (self.provider,), self.size = providers, options.size
                if self.provider in runtime.broken:
                    raise RuntimeError("no such device")

            def get_inputs(self):
                return [SimpleNamespace(name="pictures")]

            def run(self, _outputs, inputs):
                pictures = inputs["pictures"]
                assert self.size in (None, len(pictures))
                time.sleep(runtime.took_ms[self.provider] / 1000)
                runtime.asked.append(self.provider)
                return [pictures.reshape(len(pictures), -1)[:, 0]]

        self.SessionOptions = SessionOptions
        self.InferenceSession = InferenceSession

    def get_available_providers(self):
        return list(self.took_ms)


@pytest.fixture
def rings(monkeypatch, tmp_path):
    (tmp_path / "rings.json").write_text('{"faded_bias": [0.0]}')

    def load(runtime):
        monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
        name = "osu_vision.perception.onnx_network"
        monkeypatch.delitem(sys.modules, name, raising=False)
        module = importlib.import_module(name)
        answer = module.OnnxRings(tmp_path / "rings.onnx")
        runtime.asked.clear()
        return answer

    return load


@pytest.mark.parametrize(
    ("runtime", "chosen"),
    [
        (Runtime({CARD: 0.1, PROCESSOR: 2}), CARD),
        (Runtime({CARD: 2, PROCESSOR: 0.1}), PROCESSOR),
        (Runtime({PROCESSOR: 0.1}), PROCESSOR),
        (Runtime({CARD: 0.1, PROCESSOR: 2}, broken=[CARD]), PROCESSOR),
    ],
)
def test_the_quicker_one_that_works_does_the_reading(rings, runtime, chosen):
    rings(runtime)(np.zeros((1, 4, 4, 9), np.uint8))
    assert set(runtime.asked) == {chosen}


@pytest.mark.parametrize("count", [1, 8, 9, 20])
def test_the_card_gets_equal_portions_and_keeps_the_order(rings, count):
    runtime = Runtime({CARD: 0, PROCESSOR: 2})
    pictures = np.zeros((count, 4, 4, 9), np.uint8)
    pictures[:, 0, 0, 0] = np.arange(count) + 1
    answers = rings(runtime)(pictures)
    assert answers.tolist() == list(range(1, count + 1))
