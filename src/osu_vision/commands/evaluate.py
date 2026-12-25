"""Score the policy offline. The results are predictions, not gameplay.

`recordings` replays real captured frames. `exam` plays simulated maps of
every kind in a closed loop, where missed notes stay and hit notes vanish.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from osu_vision.evaluation.exam import (
    CASES,
    Rig,
    library_cases,
    sit,
    world_cup_cases,
)
from osu_vision.evaluation.recordings import score_recordings
from osu_vision.paths import DETECTOR, RINGS

PAPERS = {
    "practice": lambda: CASES,
    "library": library_cases,
    "world-cup": world_cup_cases,
}


def _names(args) -> dict:
    """The models without the folders of this computer."""
    rings = args.rings.name if args.rings else None
    return {"checkpoint": args.checkpoint.name, "rings": rings}


def _recordings(args) -> dict:
    results = []
    for result in score_recordings(
        args.checkpoint, args.rings, args.device, args.workers
    ):
        results.append(result)
        hidden = " no cursor" if result["cursor_hidden"] else ""
        print(
            f"{result['recording'] + hidden:32s}"
            f" {result['matched']:3d}/{result['objects']:<3d}"
            f"  extra {result['extra_clicks']:2d}"
            f"  great {100 * result['within_great']:5.1f}%"
            f"  error p50/p95 {result['timing_abs_p50_p95_ms']} ms",
            flush=True,
        )
    return {**_names(args), "results": results}


def _health(result: dict) -> str:
    if result["failed_ms"] is not None:
        return "FAILED"
    return f"health >= {100 * result['lowest_health']:.0f}%"


def _exam(args) -> dict:
    rig = Rig(
        args.checkpoint,
        args.rings,
        seed=args.seed,
        seconds=args.seconds,
        device=args.device,
        rhythm=args.rhythm,
        overall_difficulty=args.od,
        drain_rate=args.hp,
    )
    results = []
    for _, result in sit(PAPERS[args.paper](), [rig], args.workers):
        results.append(result)
        print(
            f"{result['case']:32s} {100 * result['accuracy']:5.1f}%"
            f"  miss {result['miss']:3d}/{result['notes']:<3d}"
            f"  error {result['error_median_ms']:+5.1f}"
            f" ± {result['error_spread_ms']:4.1f} ms"
            f"  {_health(result)}",
            flush=True,
        )
    mean = float(np.mean([r["accuracy"] for r in results]))
    survived = sum(r["failed_ms"] is None for r in results)
    print(
        f"{'mean':32s} {100 * mean:5.1f}%  survived {survived}/{len(results)}"
    )
    settings = {**asdict(rig), **_names(args)}
    settings["paper"] = args.paper
    return {"rig": settings, "mean_accuracy": mean, "results": results}


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py evaluate", description=__doc__
    )
    parser.add_argument("source", choices=("recordings", "exam"))
    parser.add_argument("--checkpoint", type=Path, default=DETECTOR)
    parser.add_argument("--rings", type=Path, default=RINGS)
    parser.add_argument(
        "--no-rings",
        dest="rings",
        action="store_const",
        const=None,
        help="Read approach rings with the detector alone",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="Games at the same time"
    )
    parser.add_argument(
        "--paper",
        choices=tuple(PAPERS),
        default="practice",
        help="Generated charts at OD 10 and HP 10, real ones as they are, or "
        "the pools of the newest osu! World Cup with their mods",
    )
    parser.add_argument("--seconds", type=float, default=Rig.seconds)
    parser.add_argument(
        "--seed", type=int, default=0, help="Another seed is another exam"
    )
    parser.add_argument(
        "--rhythm", choices=("off", "notes", "sound"), default=Rig.rhythm
    )
    parser.add_argument(
        "--od",
        type=float,
        default=Rig.overall_difficulty,
        help="Judge the exam this strictly, before mods",
    )
    parser.add_argument("--hp", type=float, default=Rig.drain_rate)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(arguments)
    report = _recordings(args) if args.source == "recordings" else _exam(args)
    if args.output:
        text = json.dumps({"gameplay": False, **report}, indent=2)
        args.output.write_text(text)
