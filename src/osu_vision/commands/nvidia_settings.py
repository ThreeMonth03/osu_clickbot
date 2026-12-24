"""Read the NVIDIA driver settings of the lab client. Changes nothing."""

import argparse
import json
from pathlib import Path

from osu_vision.capture.nvidia import inspect
from osu_vision.capture.windows import LAB_EXE


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py nvidia-settings", description=__doc__
    )
    parser.add_argument("--application", default=str(LAB_EXE))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    if args.output.exists():
        parser.error("Output already exists")
    text = json.dumps(inspect(args.application), indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(text)
