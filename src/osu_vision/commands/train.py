"""Train the object detector on CUDA. Offline; it never touches the game.

Progress is saved every minute. After Ctrl+C, a crash or a shutdown, run the
same command again to continue.
"""

import argparse
from pathlib import Path

from osu_vision.perception.detector import Shape
from osu_vision.training.detector import Settings, train


def main(arguments: list[str]) -> None:
    default = Settings()
    parser = argparse.ArgumentParser(
        prog="osu_lab.py train", description=__doc__
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--chunks",
        type=int,
        default=default.chunks,
        help=f"Length of the run; one chunk is {default.chunk} clips",
    )
    parser.add_argument("--workers", type=int, default=default.workers)
    parser.add_argument(
        "--single-frame",
        action="store_true",
        help="Show the network one frame instead of a short history",
    )
    parser.add_argument(
        "--from",
        dest="start_from",
        type=Path,
        help="Improve this model instead of starting from nothing",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Less than usual for a small correction of a trained model",
    )
    args = parser.parse_args(arguments)
    if args.output.exists():
        parser.error("Output exists; name a new model")
    if args.start_from and not args.start_from.is_file():
        parser.error("There is no such model to start from")
    # A trained network only needs small corrections.
    usual = default.learning_rate / (2 if args.start_from else 1)
    settings = Settings(
        chunks=args.chunks,
        workers=args.workers,
        shape=Shape(history=not args.single_frame),
        start_from=str(args.start_from or ""),
        learning_rate=args.learning_rate or usual,
    )
    train(args.output, settings)
