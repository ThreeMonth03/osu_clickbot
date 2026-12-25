"""Compare Windows and WSL receivers without screen capture or game input.

Identical generated pixels exercise transport and inference only. The results
are latency benchmarks, never gameplay or model accuracy results.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from osu_vision.commands.options import DEFAULT_PORT, HIGHEST_FPS, add_port
from osu_vision.commands.shadow import model_options
from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.paths import DETECTOR, RINGS, ROOT, in_project
from osu_vision.stats import percentiles
from osu_vision.transport.client import RemotePolicy, connect
from osu_vision.transport.launcher import (
    ReceiverProcess,
    windows_command,
    wsl_command,
)
from osu_vision.transport.protocol import Shot
from osu_vision.transport.wsl import direct_address, project_location

BACKENDS = (
    "windows-echo",
    "wsl-echo",
    "wsl-detector",
)
NOTE = (
    "All round trips use Windows QPC. Generated pixels, no screen capture or "
    "gameplay."
)


def parse(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py roundtrip", description=__doc__
    )
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    add_port(parser, DEFAULT_PORT + 1)
    parser.add_argument(
        "--fps",
        type=int,
        default=0,
        help="Paced requests; zero measures saturated throughput",
    )
    parser.add_argument(
        "--direct-wsl",
        action="store_true",
        help="Use the guest's NAT address instead of localhost forwarding",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    if (
        not 10 <= args.samples <= 3000
        or not 0 <= args.warmup <= 300
        or not 0 <= args.fps <= HIGHEST_FPS
    ):
        parser.error("Invalid bounded benchmark settings")
    if args.direct_wsl and not args.backend.startswith("wsl-"):
        parser.error("Direct WSL requires a WSL receiver")
    return args


def receiver_command(args, host: str, output: Path) -> list[str]:
    in_wsl = args.backend.startswith("wsl-")
    base = (
        wsl_command(*project_location(ROOT)) if in_wsl else windows_command()
    )
    return [
        *base,
        "receive",
        *("--port", str(args.port)),
        *("--bind", host),
        *("--context", "generated_pixels_latency_benchmark"),
        *("--accept-timeout", "45"),
        *("--output", in_project(output / "receiver.json")),
        *model_options(args.backend, in_project(DETECTOR), in_project(RINGS)),
    ]


def measure(policy: RemotePolicy, args) -> tuple[list[tuple[int, int]], float]:
    """Return (sent, answered) times in ns and the measured seconds."""
    frames = np.random.default_rng(42).integers(
        0, 256, (16, HEIGHT, WIDTH, 3), dtype=np.uint8
    )
    events = []
    started = next_tick = time.perf_counter()
    for seq in range(args.warmup + args.samples):
        if args.fps:
            time.sleep(max(0.0, next_tick - time.perf_counter()))
            next_tick = max(next_tick + 1 / args.fps, time.perf_counter())
        if seq == args.warmup:
            started = time.perf_counter()
        sent_ns = time.perf_counter_ns()
        frame = frames[seq % len(frames)]
        policy.ask(Shot(seq, sent_ns, sent_ns, frame))
        events.append((sent_ns, time.perf_counter_ns()))
    return events[args.warmup :], time.perf_counter() - started


def main(arguments: list[str]) -> None:
    args = parse(arguments)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    distro, _ = project_location(ROOT)
    host = direct_address(distro) if args.direct_wsl else "127.0.0.1"
    command = receiver_command(args, host, output)
    with ReceiverProcess(command, output / "receiver.log") as receiver:
        receiver.wait_ready(45)
        with connect(host, args.port) as policy:
            events, elapsed = measure(policy, args)
        if not receiver.finish(20):
            raise RuntimeError("Receiver failed; inspect receiver.log")
    result = {
        "backend": args.backend,
        "samples": args.samples,
        "warmup": args.warmup,
        "transport": "wsl_nat_direct" if args.direct_wsl else "localhost",
        "host": host,
        "request_fps": args.fps,
        "payload_bytes": WIDTH * HEIGHT * 3,
        "elapsed_s": elapsed,
        "responses_per_second": args.samples / elapsed,
        "roundtrip_ms": percentiles(
            [(end - start) / 1e6 for start, end in events]
        ),
        "note": NOTE,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2))
    (output / "events.json").write_text(json.dumps(events))
    print(json.dumps(result, indent=2))
