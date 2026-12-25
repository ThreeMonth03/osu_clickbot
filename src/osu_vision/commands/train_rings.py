"""Train the network that lists approach rings, on CUDA. Offline.

Progress is saved every minute. After Ctrl+C, a crash or a shutdown, run the
same command again to continue.
"""

import argparse
from pathlib import Path

from osu_vision.training.rings import Settings, train


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py train-rings", description=__doc__
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunks", type=int, default=Settings.chunks)
    parser.add_argument("--workers", type=int, default=Settings.workers)
    args = parser.parse_args(arguments)
    if args.output.exists():
        parser.error("Output exists; name a new model")
    train(args.output, Settings(chunks=args.chunks, workers=args.workers))
