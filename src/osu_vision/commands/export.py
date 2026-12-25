"""Turn a trained detector into files that Windows can run without PyTorch."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from unittest.mock import patch

import torch
from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.paths import DETECTOR
from osu_vision.perception.detector import ObjectDetector, load_detector


def export(model: ObjectDetector, output: Path) -> None:
    """Write the network, and next to it the facts it cannot hold."""
    channels = 3 * len(model.shape.lags_ms)
    # The last step of the exporter only serves custom operators, which this
    # network lacks, and is all that would need the `onnx` package.
    skip = patch.object(
        onnx_proto_utils, "_add_onnxscript_fn", lambda model, *_: model
    )
    example = torch.zeros(1, channels, HEIGHT, WIDTH)
    with skip, warnings.catch_warnings():
        # It announces its successor, which needs more packages.
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model, (example,), str(output), opset_version=17, dynamo=False
        )
    facts = {
        "lags_ms": model.shape.lags_ms,
        "approach_bias": model.approach_bias.tolist(),
    }
    output.with_suffix(".json").write_text(json.dumps(facts))


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py export", description=__doc__
    )
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(arguments)
    output = args.output or args.detector.with_suffix(".onnx")
    export(load_detector(args.detector, "cpu"), output)
    print(output)
