"""Align Auto recordings with their charts and save dense labels.

Without names, the two original recordings are labelled again.
"""

import argparse
import json

from osu_vision.datasets.recordings import KNOWN, label


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py label", description=__doc__
    )
    parser.add_argument(
        "recordings", nargs="*", help="Names under data/captured"
    )
    args = parser.parse_args(arguments)
    for name in args.recordings or KNOWN:
        print(json.dumps(label(name)))
