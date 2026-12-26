"""Play the map that is on screen. Run with Windows Python.

Moves the mouse and presses Z and X while the game is in the foreground.
Press Escape, switch to another window or let the time run out to stop it.
"""

from __future__ import annotations

import argparse

from osu_vision.commands import live
from osu_vision.modes import PLAYED


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py play", description=__doc__
    )
    live.add_options(parser, transport="direct", fps=240)
    parser.add_argument(
        "--flashlight",
        action="store_true",
        help="The FL mod is on: remember notes and look around for them",
    )
    parser.add_argument(
        "--lead-ms",
        type=float,
        help="Always press this early; without it, it finds out by itself",
    )
    parser.add_argument(
        "--sound",
        action="store_true",
        help="Also use the rhythm of the game's own sound",
    )
    args = live.parse(parser, arguments)
    thinking = ["--detector", args.detector, "--rings", args.rings]
    thinking.append("--play")
    if args.lead_ms is not None:
        thinking += ["--lead-ms", str(args.lead_ms)]
    if args.flashlight:
        thinking.append("--flashlight")
    seeing = ["--play", *(["--sound"] if args.sound else [])]
    live.run(args, PLAYED, thinking, seeing)
