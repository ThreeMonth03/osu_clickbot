"""The one list of commands. Each loads only what it needs.

Windows Python has no PyTorch and WSL has no DXcam, so a command module is
imported only when it runs.
"""

from __future__ import annotations

import sys
from importlib import import_module

COMMANDS = {
    "bot": "Windows: play map after map without WSL, F7 starts and stops",
    "pack": "Windows: put the bot into one folder for a double click",
    "play": "Windows: play the map on screen with mouse and keys",
    "shadow": "Windows: observe the running game, optionally record",
    "capture": "Windows: the capture half of shadow",
    "profile-capture": "Windows: time every capture stage",
    "nvidia-settings": "Windows: read driver settings",
    "roundtrip": "Windows: benchmark transport and inference",
    "receive": "WSL: the inference half of shadow",
    "charts": "Download the charts for training and the exam",
    "label": "WSL: label Auto recordings from their charts",
    "train": "WSL: train the object detector",
    "train-rings": "WSL: train the network that reads approach rings",
    "export": "WSL: turn the networks into files for Windows",
    "evaluate": "WSL: score the networks offline",
}


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = [f"  {name:<{width}}  {text}" for name, text in COMMANDS.items()]
    return "\n".join(["usage: osu_lab.py COMMAND [--help]", "", *lines])


def main(arguments: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if arguments is None else arguments
    if not arguments or arguments[0] in ("-h", "--help"):
        print(usage())
        return
    name, *rest = arguments
    if name not in COMMANDS:
        raise SystemExit(f"Unknown command: {name}\n\n{usage()}")
    module = import_module(f"osu_vision.commands.{name.replace('-', '_')}")
    module.main(rest)
