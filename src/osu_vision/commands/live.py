"""Run the two halves of a live session: WSL thinks, Windows sees and acts."""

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
    RINGS,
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


def add_options(parser: argparse.ArgumentParser, transport: str, fps: int):
    """Add what every live session needs, with the defaults of this one."""
    parser.add_argument("--detector", default=in_project(DETECTOR))
    parser.add_argument("--rings", default=in_project(RINGS))
    parser.add_argument(
        "--transport",
        choices=("localhost", "direct"),
        default=transport,
        help="Direct uses the WSL NAT address instead of forwarding",
    )
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--fps", type=int, default=fps)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--context", default="operator_started_session")
    add_port(parser)
    parser.add_argument("--wait-foreground", type=float, default=30)


def parse(
    parser: argparse.ArgumentParser, arguments: list[str]
) -> argparse.Namespace:
    args = parser.parse_args(arguments)
    check_bounds(parser, args)
    return args


def _receiver(args, host: str, out: Path, extra: list[str]) -> ReceiverProcess:
    command = [
        *wsl_command(*project_location(ROOT)),
        "receive",
        *("--port", str(args.port)),
        *("--bind", host),
        *("--context", args.context),
        *("--accept-timeout", "60"),
        *("--output", in_project(out / "receiver.json")),
        *extra,
    ]
    if args.record:
        command += ["--record", in_project(CAPTURED / out.name)]
    return ReceiverProcess(command, out / "receiver.log")


def _capture(args, host: str, out: Path, extra: list[str]) -> list[str]:
    return [
        *windows_command(),
        "capture",
        "--playfield",
        *("--seconds", str(args.seconds)),
        *("--fps", str(args.fps)),
        *("--host", host),
        *("--port", str(args.port)),
        *("--wait-foreground", str(args.wait_foreground)),
        *("--output", str(out / "capture.json")),
        *extra,
    ]


def run(args, mode: str, thinking: list[str], seeing: list[str]) -> None:
    """Start both halves, wait for them, and leave a report of the run."""
    distro, _ = project_location(ROOT)
    direct = args.transport == "direct"
    host = direct_address(distro) if direct else "127.0.0.1"
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "host": host,
        "run_id": run_id,
        "mode": mode,
        "project": str(ROOT),
    }
    (out / "run.json").write_text(json.dumps(config, indent=2))
    with _receiver(args, host, out, thinking) as receiver:
        receiver.wait_ready()
        captured = subprocess.run(
            _capture(args, host, out, seeing),
            cwd=ROOT,
            creationflags=NO_WINDOW,
            check=False,
        )
        success = receiver.finish() and captured.returncode == 0
    print(json.dumps({"run_directory": str(out), "success": success}))
    raise SystemExit(0 if success else 1)
