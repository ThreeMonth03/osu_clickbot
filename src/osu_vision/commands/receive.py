"""Receive frames, answer with predictions, optionally record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from osu_vision.commands.options import add_port
from osu_vision.modes import OBSERVED, PLAYED
from osu_vision.paths import REPORTS
from osu_vision.transport.receiver import Echo, Policy, Receiver
from osu_vision.transport.recording import Recorder
from osu_vision.transport.wsl import private_ipv4

METADATA_COLUMNS = ["seq", "capture_windows_qpc_ns", "sent_windows_qpc_ns"]


def parse(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py receive", description=__doc__
    )
    add_port(parser)
    parser.add_argument(
        "--bind",
        default="127.0.0.1",
        type=private_ipv4,
        help="Exact local address; the default stays loopback-only",
    )
    parser.add_argument(
        "--detector", help="Object detector; without one, only echo"
    )
    parser.add_argument("--rings", help="Reader of crowded approach rings")
    parser.add_argument(
        "--play",
        action="store_true",
        help="Answer with commands for the Windows half to carry out",
    )
    parser.add_argument("--flashlight", action="store_true")
    parser.add_argument("--lead-ms", type=float)
    parser.add_argument("--record", help="New directory for raw frames")
    parser.add_argument(
        "--context",
        default="unspecified_screen",
        help="Operator description; never supplied to the model",
    )
    parser.add_argument("--accept-timeout", type=float, default=120)
    parser.add_argument(
        "--output", type=Path, default=REPORTS / "receiver.json"
    )
    args = parser.parse_args(arguments)
    if args.play and not args.detector:
        parser.error("--play needs a --detector")
    return args


def load(args) -> Policy:
    if args.play:
        import torch

        from osu_vision.perception.ring_network import load_eyes
        from osu_vision.play.brain import Brain, Setup
        from osu_vision.play.remembered import Delay

        device = "cuda" if torch.cuda.is_available() else "cpu"
        eyes = load_eyes(args.detector, args.rings, device)
        setup = Setup.with_lead(args.lead_ms, args.flashlight, Delay())
        return Brain(eyes, setup, device)
    if args.detector:
        from osu_vision.transport.planner import Planner

        return Planner(args.detector, args.rings)
    return Echo()


def open_recorder(args, policy: Policy) -> Recorder | None:
    if not args.record:
        return None
    metadata = {
        "context": args.context,
        "checkpoint": args.detector,
        "action_applied": args.play,
        "metadata_columns": METADATA_COLUMNS,
        "inference_inputs": "pixels_and_onset_strengths",
        "model_task": policy.task,
    }
    return Recorder(args.record, metadata)


def main(arguments: list[str]) -> None:
    args = parse(arguments)
    cv2.setNumThreads(1)
    policy = load(args)
    recorder = open_recorder(args, policy)
    receiver = Receiver(policy, recorder)
    recording = error = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        receiver.listen((args.bind, args.port), args.accept_timeout)
    except (Exception, KeyboardInterrupt) as failure:  # noqa: BLE001 - reported
        error = str(failure) or type(failure).__name__
    finally:
        if recorder:
            recording = recorder.close()
    result = {
        **receiver.report(),
        "mode": PLAYED if args.play else OBSERVED,
        "context": args.context,
        "stop_reason": "error" if error else "peer_closed",
        "error": error,
        "recording": recording,
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    if error or (recording and recording["error"]):
        raise SystemExit(1)
