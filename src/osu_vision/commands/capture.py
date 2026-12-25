"""Capture only the isolated osu client. Run with Windows Python.

Frames go to the receiver, with the rhythm of the game's own sound if asked.
Input is only sent with --play, which the `play` command adds.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import dxcam  # pyright: ignore[reportMissingImports] - Windows only

from osu_vision.capture.reader import LatestFrame
from osu_vision.capture.session import Session
from osu_vision.capture.sound import SoundReader
from osu_vision.capture.target import Target, find_target
from osu_vision.capture.windows import displays
from osu_vision.commands.options import add_port, check_bounds
from osu_vision.modes import OBSERVED, PLAYED
from osu_vision.paths import REPORTS
from osu_vision.play.performer import Performer, Stage
from osu_vision.play.stagehand import Guard, Prompter, Stagehand
from osu_vision.transport.client import connect
from osu_vision.transport.wsl import private_ipv4


def parse(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py capture", description=__doc__
    )
    parser.add_argument(
        "--pid",
        type=int,
        help="Optional PID; the executable must still be the isolated lab",
    )
    parser.add_argument("--host", default="127.0.0.1", type=private_ipv4)
    add_port(parser)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--fps", type=int, default=120)
    parser.add_argument(
        "--output", type=Path, default=REPORTS / "windows_capture.json"
    )
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Read geometry only, without capturing",
    )
    parser.add_argument(
        "--wait-foreground",
        type=float,
        default=0,
        help="Wait bounded seconds for the user to foreground osu",
    )
    parser.add_argument(
        "--playfield",
        action="store_true",
        help="Crop the centred 512x384 playfield of the default layout",
    )
    parser.add_argument(
        "--storyboard-shift",
        action="store_true",
        help="Legacy +8 osu px vertical offset, only if the layout uses it",
    )
    parser.add_argument(
        "--sound",
        action="store_true",
        help="Also hear the game itself, and nothing else on this computer",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Carry out the answers with the mouse and the keys",
    )
    args = parser.parse_args(arguments)
    check_bounds(parser, args)
    if args.play and not args.playfield:
        parser.error("--play needs --playfield to know where to point")
    return args


def open_camera(target: Target, backend: str = "dxgi"):
    return dxcam.create(
        device_idx=target.display.device_idx,
        output_idx=target.display.output_idx,
        output_color="BGR",
        max_buffer_len=4,
        backend=backend,
    )


def snapshot(target: Target, geometry: dict, output: Path) -> None:
    camera = open_camera(target)
    try:
        frame = camera.grab(region=target.output_region, new_frame_only=False)
        if frame is None or target.problem():
            raise RuntimeError(
                "No valid snapshot: frame unavailable or window changed"
            )
    finally:
        camera.release()
    image = output.with_suffix(".png")
    cv2.imwrite(str(image), frame)
    output.write_text(
        json.dumps({**geometry, "mode": "observation_snapshot"}, indent=2)
    )
    print(json.dumps({**geometry, "image": str(image)}))


@contextmanager
def open_session(target: Target, args, ears) -> Iterator[Session]:
    """Connect to the receiver, and to the mouse and keys if asked."""
    with connect(args.host, args.port) as policy:
        if not args.play:
            yield Session(target, policy, ears)
            return
        from osu_vision.play.keys import WindowsHands, stop_key_down

        guard = Guard(target, stop_key_down)
        performer = Performer(WindowsHands(Stage(target.region)))
        with Stagehand(performer, guard) as stagehand:
            session = Session(guard, Prompter(policy, performer), ears)
            yield session
        session.result.played = stagehand.report()


def observe(target: Target, args) -> tuple[Session, str | None]:
    """Capture until the time is up; also return what went wrong with sound."""
    camera = open_camera(target)
    reader = LatestFrame(camera)
    ears = SoundReader(target.pid) if args.sound else None
    try:
        with open_session(target, args, ears) as session:
            if ears:
                ears.start()
            camera.start(
                region=target.output_region,
                target_fps=args.fps,
                video_mode=False,
            )
            reader.start()
            session.run(reader, args.seconds)
    finally:
        reader.ask_to_stop()
        camera.stop()
        reader.join()
        camera.release()
        if ears:
            ears.stop()
    return session, ears.error if ears else None


def main(arguments: list[str]) -> None:
    args = parse(arguments)
    cv2.setNumThreads(1)
    target = find_target(args.pid, args.playfield, args.storyboard_shift)
    geometry = {
        **target.as_dict(),
        "crop": "default_playfield" if args.playfield else "full_client",
        "storyboard_shift": args.storyboard_shift,
    }
    if args.inspect:
        screens = [display.as_dict() for display in displays()]
        print(json.dumps({**geometry, "displays": screens}, indent=2))
        return
    target.wait_for_foreground(args.wait_foreground)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.snapshot:
        snapshot(target, geometry, args.output)
        return
    session, sound_error = observe(target, args)
    measured = session.result
    result = {
        **geometry,
        "requested_fps": args.fps,
        "mode": PLAYED if args.play else OBSERVED,
        "sound_error": sound_error,
        **measured.as_dict(),
    }
    args.output.write_text(json.dumps(result, indent=2))
    if measured.last_frame is not None:
        cv2.imwrite(str(args.output.with_suffix(".png")), measured.last_frame)
    print(json.dumps(result, indent=2))
    if measured.error:
        raise SystemExit(1)
