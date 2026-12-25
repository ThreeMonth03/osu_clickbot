"""Download the real charts for training and the exam. Songs are not needed.

Every file is checked against the checksum in `datasets/library.json`.
"""

import argparse
from collections import Counter

from osu_vision.datasets.library import (
    EXAM,
    TRAINING,
    WORLD_CUP,
    fetch,
)


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py charts", description=__doc__
    )
    parser.parse_args(arguments)
    counts = Counter()
    for entry, outcome in fetch((TRAINING, EXAM, WORLD_CUP)):
        counts["saved" if outcome == "ok" else "refused"] += 1
        if outcome != "ok":
            print(f"{entry.map} {entry.name}: {outcome}")
    print(f"{counts['saved']} saved, {counts['refused']} refused")
    raise SystemExit(1 if counts["refused"] else 0)
