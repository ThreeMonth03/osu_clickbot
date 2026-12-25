"""Run an exported network with ONNX Runtime, for a computer without PyTorch.

The `export` command writes two files: the network itself, and the few facts
that a checkpoint also remembers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime  # pyright: ignore[reportMissingImports] - Windows only

THREADS = 8  # More make single frames later, not faster.
# DirectML uses any graphics card, but is a separate build of the package.
PROVIDERS = "DmlExecutionProvider", "CPUExecutionProvider"


class OnnxNetwork:
    def __init__(self, path: Path):
        facts = json.loads(path.with_suffix(".json").read_text())
        self.lags_ms: tuple[float, ...] = tuple(facts["lags_ms"])
        self.approach_bias = np.array(facts["approach_bias"])
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        present = onnxruntime.get_available_providers()
        self._session = onnxruntime.InferenceSession(
            str(path),
            options,
            providers=[p for p in PROVIDERS if p in present],
        )
        self._input = self._session.get_inputs()[0].name

    def __call__(self, pixels: np.ndarray) -> np.ndarray:
        x = pixels.transpose(2, 0, 1)[None].astype(np.float32) / 255
        return self._session.run(None, {self._input: x})[0][0]
