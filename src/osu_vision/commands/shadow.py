"""Observe the running game for a bounded time. Run with Windows Python.

Starts the WSL receiver from this project, then captures. It never sends input.
"""

from __future__ import annotations

import argparse

from osu_vision.commands import live
from osu_vision.modes import OBSERVED

BACKENDS = ("wsl-detector", "wsl-echo")


def model_options(backend: str, detector: str, rings: str) -> list[str]:
    if not backend.endswith("detector"):
        return []
    return ["--detector", detector, "--rings", rings]


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py shadow", description=__doc__
    )
    parser.add_argument("--backend", choices=BACKENDS, default=BACKENDS[0])
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Do not listen to the rhythm of the game's sound",
    )
    live.add_options(parser, transport="localhost", fps=120)
    args = live.parse(parser, arguments)
    thinking = model_options(args.backend, args.detector, args.rings)
    live.run(args, OBSERVED, thinking, [] if args.no_sound else ["--sound"])
