"""Play on Windows alone, map after map. Run with Windows Python.

F7 starts playing the map on screen, and F7 or Escape stops it. The bot also
stops when the game loses the focus. F8 says whether the map has Flashlight.
Close this window to quit.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from osu_vision.capture.camera import filming
from osu_vision.capture.session import Measurements
from osu_vision.capture.target import find_target
from osu_vision.commands.options import LONGEST_RUN_S
from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.paths import DETECTOR, RINGS
from osu_vision.perception.onnx_network import onnx_eyes
from osu_vision.perception.perception import Eyes
from osu_vision.play.brain import Brain, Setup
from osu_vision.play.keys import ESCAPE, F7, F8, is_down
from osu_vision.play.live import on_stage
from osu_vision.transport.protocol import Shot

REASONS = {
    "stop_key": "你按了停止鍵",
    "game_lost_foreground": "遊戲不在前景",
    "window_geometry_changed": "遊戲視窗移動或改變大小",
    "window_changed_during_capture": "擷取途中切換了視窗",
    "duration": "時間到",
}


def wait_for(*keys: int) -> int:
    """Return the first of the keys that was pressed and let go again."""
    while not (pressed := [key for key in keys if is_down(key)]):
        time.sleep(0.01)
    while is_down(pressed[0]):
        time.sleep(0.01)
    return pressed[0]


def crowded_picture() -> np.ndarray:
    """Notes with their rings. An empty picture would be quicker to read."""
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    for number in range(8):
        centre = 48 + 64 * (number % 4), 72 + 80 * (number // 4)
        cv2.circle(frame, centre, 18, (90, 60, 40), -1)
        cv2.circle(frame, centre, 18, (255, 255, 255), 2)
        cv2.circle(frame, centre, 24 + number, (255, 255, 255), 1)
    return frame


def check(eyes: Eyes, setup: Setup) -> str:
    """Think about one picture for a while; nothing is pressed."""
    brain, frame = Brain(eyes, setup), crowded_picture()
    took_ms = []
    for number in range(120):
        started = time.perf_counter_ns()
        brain.think(Shot(number, started, started, frame))
        took_ms.append((time.perf_counter_ns() - started) / 1e6)
    usual, slow = np.percentile(took_ms, [50, 95])
    try:
        find_target()
        game = "找到遊戲了"
    except (RuntimeError, ValueError):
        game = "還沒有找到遊戲，請先打開它"
    return f"每張畫面想 {usual:.0f} 毫秒，慢的時候 {slow:.0f} 毫秒。{game}。"


def play_once(eyes: Eyes, setup: Setup, args) -> Measurements:
    target = find_target()
    target.wait_for_foreground(0)
    brain = Brain(eyes, setup)
    with (
        on_stage(target, brain, stop_keys=(ESCAPE, F7)) as session,
        filming(target, args.fps) as reader,
    ):
        session.run(reader, args.seconds)
    return session.result


def describe(result: Measurements) -> str:
    why = REASONS.get(result.stop_reason, result.error or result.stop_reason)
    played = result.played or {}
    latency = result.as_dict()["dxgi_update_to_response_ms"]
    return (
        f"已停止：{why}。按了 {played.get('presses', 0)} 下，"
        f"每秒看 {result.as_dict()['processed_fps']:.0f} 張畫面，"
        f"反應 {latency.get('p50', 0):.0f} 毫秒。"
    )


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py bot", description=__doc__
    )
    parser.add_argument(
        "--network", type=Path, default=DETECTOR.with_suffix(".onnx")
    )
    parser.add_argument(
        "--rings", type=Path, default=RINGS.with_suffix(".onnx")
    )
    parser.add_argument("--flashlight", action="store_true")
    parser.add_argument("--lead-ms", type=float, default=0.0)
    parser.add_argument("--fps", type=int, default=240)
    parser.add_argument("--seconds", type=float, default=LONGEST_RUN_S)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only time the network and look for the game, then quit",
    )
    args = parser.parse_args(arguments)
    cv2.setNumThreads(1)
    eyes = onnx_eyes(args.network, args.rings)
    setup = Setup(args.flashlight, args.lead_ms)
    print(check(eyes, setup))
    if args.check:
        return
    print("準備好了。在遊戲裡開始譜面後按 F7，再按 F7 或 Esc 停止。")
    print("譜面有 Flashlight 時，先按 F8 切換。")
    while True:
        if wait_for(F7, F8) == F8:
            setup = replace(setup, flashlight=not setup.flashlight)
            print(f"Flashlight：{'開' if setup.flashlight else '關'}")
            continue
        try:
            print("開始打。", flush=True)
            print(describe(play_once(eyes, setup, args)), flush=True)
        except (RuntimeError, ValueError) as error:
            print(f"沒有開始：{error}", flush=True)
        while is_down(F7):  # It may have been the key that stopped.
            time.sleep(0.01)
