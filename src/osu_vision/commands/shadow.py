"""Observe the running game for a bounded time. Run with Windows Python.

Starts the WSL receiver from this project, then captures. It never sends input.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from osu_vision.commands.options import add_port, check_bounds
from osu_vision.paths import (
    CAPTURED,
    DETECTOR,
    ROOT,
    RUNS,
    in_project,
)
from osu_vision.transport.launcher import (
    ReceiverProcess,
    windows_command,
    wsl_command,
)
from osu_vision.transport.wsl import (
    NO_WINDOW,
    direct_address,
    project_location,
)

BACKENDS = ("wsl-detector", "wsl-echo")


def parse(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py shadow", description=__doc__
    )
    parser.add_argument("--backend", choices=BACKENDS, default=BACKENDS[0])
    parser.add_argument("--detector", default=in_project(DETECTOR))
    parser.add_argument(
        "--transport",
        choices=("localhost", "direct"),
        default="localhost",
        help="Direct uses the WSL NAT address instead of forwarding",
    )
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--fps", type=int, default=120)
    parser.add_argument("--record", action="store_true")
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Do not listen to the rhythm of the game's sound",
    )
    parser.add_argument("--context", default="operator_started_observation")
    add_port(parser)
    parser.add_argument("--wait-foreground", type=float, default=30)
    args = parser.parse_args(arguments)
    check_bounds(parser, args)
    return args


def model_options(backend: str, detector: str) -> list[str]:
    return ["--detector", detector] if backend.endswith("detector") else []


def start_receiver(args, host: str, out: Path) -> ReceiverProcess:
    command = [
        *wsl_command(*project_location(ROOT)),
        "receive",
        *("--port", str(args.port)),
        *("--bind", host),
        *("--context", args.context),
        *("--accept-timeout", "60"),
        *("--output", in_project(out / "receiver.json")),
        *model_options(args.backend, args.detector),
    ]
    if args.record:
        command += ["--record", in_project(CAPTURED / out.name)]
    return ReceiverProcess(command, out / "receiver.log")


def capture_command(args, host: str, out: Path) -> list[str]:
    command = [
        *windows_command(),
        "capture",
        "--playfield",
        *("--seconds", str(args.seconds)),
        *("--fps", str(args.fps)),
        *("--host", host),
        *("--port", str(args.port)),
        *("--wait-foreground", str(args.wait_foreground)),
        *("--output", str(out / "capture.json")),
    ]
    if not args.no_sound:
        command.append("--sound")
    return command


def main(arguments: list[str]) -> None:
    args = parse(arguments)
    direct = args.transport == "direct"
    distro, _ = project_location(ROOT)
    host = direct_address(distro) if direct else "127.0.0.1"
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "host": host,
        "run_id": run_id,
        "mode": "shadow_no_inputs",
        "project": str(ROOT),
    }
    (out / "run.json").write_text(json.dumps(config, indent=2))
    with start_receiver(args, host, out) as receiver:
        receiver.wait_ready()
        captured = subprocess.run(
            capture_command(args, host, out),
            cwd=ROOT,
            creationflags=NO_WINDOW,
            check=False,
        )
        success = receiver.finish() and captured.returncode == 0
    print(json.dumps({"run_directory": str(out), "success": success}))
    raise SystemExit(0 if success else 1)
