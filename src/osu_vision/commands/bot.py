"""Play on Windows alone, map after map. Run with Windows Python.

F7 starts playing the map on screen, and Shift with F7 one with Flashlight. F7
or Escape stops it, and so does leaving the game. Between maps, F4 and F5 make
every press later or earlier. Close this window to quit.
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
from osu_vision.paths import BOT_SETTINGS, DETECTOR, RINGS
from osu_vision.perception.onnx_network import on_graphics_card, onnx_eyes
from osu_vision.perception.perception import Eyes
from osu_vision.play.brain import Brain, Setup
from osu_vision.play.keys import ESCAPE, F4, F5, F7, SHIFT, is_down
from osu_vision.play.live import on_stage
from osu_vision.play.remembered import recall_lead, remember_lead
from osu_vision.transport.protocol import Shot

REASONS = {
    "stop_key": "你按了停止鍵",
    "game_lost_foreground": "遊戲不在前景",
    "window_geometry_changed": "遊戲視窗移動或改變大小",
    "window_changed_during_capture": "擷取途中切換了視窗",
    "duration": "時間到",
}


def wait_for(*keys: int) -> tuple[int, bool]:
    """The first key that was pressed and let go, and whether with Shift."""
    while not (pressed := [key for key in keys if is_down(key)]):
        time.sleep(0.01)
    shifted = is_down(SHIFT)
    while is_down(pressed[0]):
        time.sleep(0.01)
    return pressed[0], shifted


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
    where = "顯示卡" if on_graphics_card(eyes) else "處理器"
    try:
        find_target()
        game = "找到遊戲了"
    except (RuntimeError, ValueError):
        game = "還沒有找到遊戲，請先打開它"
    return (
        f"用{where}判斷，因為在這台電腦上比較快。\n"
        f"每張畫面想 {usual:.0f} 毫秒，慢的時候 {slow:.0f} 毫秒。{game}。"
    )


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


def describe_lead(lead_ms: float) -> str:
    if not lead_ms:
        return "現在不提早也不延後。"
    direction = "延後" if lead_ms < 0 else "提早"
    return f"現在{direction} {abs(lead_ms):g} 毫秒按。"


def press_earlier(setup: Setup, by_ms: float) -> Setup:
    """Change the time of every press, now and after the next start."""
    lead_ms = setup.lead_ms + by_ms
    remember_lead(BOT_SETTINGS, lead_ms)
    print(describe_lead(lead_ms))
    return replace(setup, lead_ms=lead_ms)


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
    parser.add_argument(
        "--lead-ms",
        type=float,
        help="Press this early; without it, as set with F4 and F5 last time",
    )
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
    lead_ms = args.lead_ms
    if lead_ms is None:
        lead_ms = recall_lead(BOT_SETTINGS)
    setup = Setup(args.flashlight, lead_ms)
    print(check(eyes, setup))
    if args.check:
        return
    print("準備好了。在遊戲裡開始譜面後按 F7，再按 F7 或 Esc 停止。")
    print("譜面有 Flashlight 時，改按 Shift+F7 開始。")
    print(f"F4 延後、F5 提早，每次 1 毫秒。{describe_lead(setup.lead_ms)}")
    while True:
        key, shifted = wait_for(F7, F4, F5)
        if key != F7:
            setup = press_earlier(setup, 1 if key == F5 else -1)
            continue
        dark = args.flashlight or shifted
        try:
            print(f"開始打{'（Flashlight）' if dark else ''}。", flush=True)
            result = play_once(eyes, replace(setup, flashlight=dark), args)
            print(describe(result), flush=True)
        except (RuntimeError, ValueError) as error:
            print(f"沒有開始：{error}", flush=True)
        while is_down(F7):  # It may have been the key that stopped.
            time.sleep(0.01)
