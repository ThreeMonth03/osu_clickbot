"""Command-line options and limits that several commands share."""

import argparse

DEFAULT_PORT = 18741
LONGEST_RUN_S, HIGHEST_FPS = 600, 360


def add_port(parser: argparse.ArgumentParser, default=DEFAULT_PORT) -> None:
    parser.add_argument("--port", type=int, default=default)


def check_bounds(parser: argparse.ArgumentParser, args) -> None:
    """Every observation ends by itself."""
    if (
        not 0 < args.seconds <= LONGEST_RUN_S
        or not 1 <= args.fps <= HIGHEST_FPS
    ):
        parser.error(
            f"seconds must be 0..{LONGEST_RUN_S} and fps 1..{HIGHEST_FPS}"
        )
