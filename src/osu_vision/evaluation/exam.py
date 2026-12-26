"""The fixed SIMULATED exam every policy sits: jumps, streams, tech and more.

The whole live pipeline plays in a closed loop: pixels, detector, tracker,
pilot and performer, with uneven frames and delay. Practice charts use seeds
training never sees; the real charts are held out entirely.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch

from osu_vision.control.command import Command
from osu_vision.control.controller import CENTRE, Controller, Timing
from osu_vision.control.pilot import Pilot
from osu_vision.datasets.beatmap import Chart, load_archive
from osu_vision.datasets.library import EXAM, WORLD_CUP, entries, read
from osu_vision.datasets.mods import split_mods, with_mods
from osu_vision.datasets.music import drum_onsets, song_onsets
from osu_vision.datasets.patterns import (
    EASY,
    HARD,
    Difficulty,
    practice_chart,
)
from osu_vision.datasets.stacking import stacked
from osu_vision.datasets.style import Style, fit_chart, lab_style, sample_style
from osu_vision.evaluation.game import Game
from osu_vision.paths import BEATMAPS
from osu_vision.perception.perception import FLASHLIGHT, Perception, Sight
from osu_vision.perception.rhythm import Rhythm
from osu_vision.perception.ring_network import load_eyes
from osu_vision.play.performer import Performer
from osu_vision.workers import worker_pool

EXAM_SEED = 990_000  # Training seeds stay far below.
# Fast, but still possible for a person before DT is added.
HARD_EXAM = replace(HARD, bpm=(160, 230))
HELD_OUT_ARCHIVE = "39804"


@dataclass(frozen=True)
class Case:
    """One chart to play.

    `source` is a family, a held-out difficulty, or #map of the library.
    """

    name: str
    source: str
    hard: bool = True
    approach_rate: float = 9.3
    circle_size: float = 4.0
    start_s: float = 0.0  # Real charts only.
    other_skin: bool = False
    mods: str = ""


@dataclass(frozen=True)
class Rig:
    """How the policy is connected to the simulated game."""

    checkpoint: Path
    rings: Path | None = None
    seed: int = 0
    seconds: float = 20.0
    # As measured in the first real plays, on an i7-13700K without its GPU.
    fps: float = 45.0
    jitter_ms: float = 4.0
    screen_ms: float = 17.0  # What a captured frame shows is this old.
    wait_ms: float = 22.0  # It waits up to this long for its turn.
    think_ms: float = 17.0
    think_jitter_ms: float = 2.0
    rhythm: str = "off"  # Or "notes", or "sound".
    sound_late_ms: float = 25.0  # Unknown to the policy.
    # How early it begins to press. It finds the delay above on its own.
    lead_ms: float = 20.0
    device: str = "cpu"
    # Every chart is judged this strictly, whatever its own values are.
    overall_difficulty: float = 10.0
    drain_rate: float = 10.0


CASES = (
    Case("jump", "jump"),
    Case("jump easy", "jump", False, 8, 3.5),
    Case("jump AR10.3", "jump", True, 10.3),
    Case("jump CS6", "jump", True, 9.3, 6),
    Case("jump CS8", "jump", True, 9.3, 8),
    Case("jump CS10", "jump", True, 9.3, 10),
    Case("mixed CS10", "mixed", False, 8, 10),
    Case("stream", "stream"),
    Case("stream easy", "stream", False, 8, 4),
    Case("tech", "tech"),
    Case("tech easy", "tech", False, 8, 4),
    Case("stack", "stack"),
    Case("slider", "slider"),
    Case("slider easy", "slider", False, 7, 4),
    Case("mixed", "mixed"),
    Case("mixed AR11", "mixed", True, 11),
    Case("mixed easy AR5", "mixed", False, 5, 4),
    Case("mixed easy AR2", "mixed", False, 2, 3),
    Case("mixed skin A", "mixed", other_skin=True),
    Case("mixed skin B", "jump", other_skin=True),
    Case("mixed skin C", "tech", other_skin=True),
    Case("real Another", "[Another]", True, 9, 4, 90),
    Case("real Another late", "[Another]", True, 9, 4, 160),
    Case("real 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90),
    Case("real 4DIM late", "[FOUR DIMENSIONS]", True, 9, 4, 180),
    Case("HD jump", "jump", mods="HD"),
    Case("HD stream", "stream", mods="HD"),
    Case("HD tech", "tech", mods="HD"),
    Case("HD easy", "mixed", False, 8, 4, mods="HD"),
    Case("HD 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="HD"),
    Case("HR mixed", "mixed", True, 9, 4, mods="HR"),
    Case("HR 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="HR"),
    Case("DT easy", "mixed", False, 9, 4, mods="DT"),
    Case("DT jump", "jump", False, 9, 4, mods="DT"),
    Case("DT 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="DT"),
    Case("HT mixed", "mixed", True, 9, 4, mods="HT"),
    Case("EZ mixed", "mixed", True, 9, 4, mods="EZ"),
    Case("EZ 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="EZ"),
    Case("HDHR mixed", "mixed", True, 9, 4, mods="HDHR"),
    Case("HDDT easy", "mixed", False, 9, 4, mods="HDDT"),
    # Speed mods reach past the ends of the scales: notes stay for 2400 ms at
    # AR 0 with HT, and OD 10 leaves only 13 ms with DT.
    Case("HT AR0", "mixed", False, 0, 3, mods="HT"),
    Case("HDHT AR0", "mixed", False, 0, 3, mods="HDHT"),
    Case("EZHT 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="EZHT"),
    Case("HRDT mixed", "mixed", False, 9, 4, mods="HRDT"),
    Case("HRDT 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="HRDT"),
    Case("HDHRDT mixed", "mixed", False, 9, 4, mods="HDHRDT"),
    Case("FL jump", "jump", False, 9, 4, mods="FL"),
    Case("FL stream", "stream", True, 9, 4, mods="FL"),
    Case("FL mixed", "mixed", True, 9, 4, mods="FL"),
    Case("FL 4DIM", "[FOUR DIMENSIONS]", True, 9, 4, 90, mods="FL"),
    Case("extreme slider", "extreme slider"),
    Case("extreme slider easy", "extreme slider", False, 7, 4),
)


LIBRARY_MODS = "HD", "HR", "DT"  # In turn, on top of a run without any.


def library_cases() -> tuple[Case, ...]:
    """Real charts of every difficulty, each once as it is and once modded."""
    listed = entries(EXAM)
    return tuple(
        Case(
            f"{entry.stars:.1f} {entry.name[:24]}{'+' + mods if mods else ''}",
            f"#{entry.map}",
            mods=mods,
        )
        for index, entry in enumerate(listed)
        for mods in ("", LIBRARY_MODS[index % len(LIBRARY_MODS)])
    )


def world_cup_cases() -> tuple[Case, ...]:
    """What the best human players were asked, once each."""
    return tuple(
        Case(
            f"{entry.stars:.1f} {entry.name[:24]} {entry.mods}".rstrip(),
            f"#{entry.map}",
            mods=entry.mods,
        )
        for entry in entries(WORLD_CUP)
    )


def _chart(case: Case, rig: Rig, rng: np.random.Generator) -> Chart:
    chart = _notes(case, rig, rng)
    if not case.source.startswith("#"):  # Those keep their own values.
        chart = replace(
            chart,
            overall_difficulty=rig.overall_difficulty,
            drain_rate=rig.drain_rate,
        )
    return with_mods(chart, case.mods)


def _from_library(case: Case, rig: Rig, rng: np.random.Generator) -> Chart:
    """An excerpt that starts anywhere but in the last seconds."""
    listed = entries(EXAM) + entries(WORLD_CUP)
    chart = next(read(e) for e in listed if case.source == f"#{e.map}")
    times = np.array([obj.start_ms for obj in chart.objects])
    latest = max(times[0], times[-1] - 1000 * rig.seconds)
    start = rng.choice(times[times <= latest])
    chosen = [
        obj
        for obj in chart.objects
        if start <= obj.start_ms < start + 1000 * rig.seconds
    ]
    return replace(chart, objects=chosen)


def _notes(case: Case, rig: Rig, rng: np.random.Generator) -> Chart:
    if case.source.startswith("#"):
        return _from_library(case, rig, rng)
    difficulty = Difficulty(case.approach_rate, case.circle_size)
    if not case.source.startswith("["):
        level = HARD_EXAM if case.hard else EASY
        return practice_chart(case.source, rng, rig.seconds, level, difficulty)
    archive = load_archive(BEATMAPS / f"{HELD_OUT_ARCHIVE}.osz")
    chart = next(c for c in archive if case.source in c.name)
    start = chart.objects[0].start_ms + 1000 * case.start_s
    chosen = [
        obj
        for obj in chart.objects
        if start <= obj.start_ms < start + 1000 * rig.seconds
    ]
    return replace(chart, objects=chosen)


def _style(case: Case, chart: Chart, rng: np.random.Generator) -> Style:
    hidden = "HD" in split_mods(case.mods)
    if not case.other_skin:
        return replace(lab_style(rng, chart), hidden=hidden)
    return replace(
        sample_style(rng),
        preempt=chart.preempt_ms,
        osu_radius=chart.radius,
        hidden=hidden,
    )


class _Sound:
    """What a loopback recording would hear: the song and own hit sounds."""

    def __init__(self, case: Case, chart: Chart, rig: Rig, rng):
        if case.source.startswith("["):
            archive = BEATMAPS / f"{HELD_OUT_ARCHIVE}.osz"
            self._onsets = song_onsets(archive)
        else:
            self._onsets = drum_onsets(chart.beat_ms, rig.seconds, rng)
        self._late_ms = rig.sound_late_ms
        self._hits: list[float] = []
        self._loud = float(np.quantile(self._onsets.strengths, 0.98))
        self._heard_ms = -np.inf

    def hit(self, now: float) -> None:
        self._hits.append(now)

    def until(self, now: float):
        """Times and strengths since the last call, by the capture clock."""
        begin = self._heard_ms if np.isfinite(self._heard_ms) else now - 500
        self._heard_ms = now
        late = self._late_ms
        times, strengths = self._onsets.between(begin - late, now - late)
        own = np.array([h for h in self._hits if begin <= h + late < now])
        self._hits = [h for h in self._hits if h + late >= now]
        return (
            np.concatenate([times, own]) + late,
            np.concatenate([strengths, np.full(len(own), self._loud)]),
        )


@dataclass
class Table:
    """One game with a policy sitting in front of it."""

    chart: Chart
    game: Game
    sound: _Sound | None

    @classmethod
    def set_up(cls, case: Case, rig: Rig) -> Table:
        # The place on the paper, or the map, decides what is drawn.
        number = CASES.index(case) if case in CASES else len(CASES)
        if case.source.startswith("#"):
            number = int(case.source[1:])
        rng = np.random.default_rng((EXAM_SEED + rig.seed, number))
        chart = _chart(case, rig, rng)
        style = _style(case, chart, rng)
        chart = stacked(fit_chart(chart, style))
        game = Game(chart, style, rng, "FL" in split_mods(case.mods))
        hears = rig.rhythm == "sound"
        return cls(
            chart, game, _Sound(case, chart, rig, rng) if hears else None
        )


class _Hands:
    """Hold the cursor and keys where the simulated game can see them."""

    def __init__(self):
        self.command = Command(CENTRE.real, CENTRE.imag, False, 0)

    def move(self, x: float, y: float) -> None:
        self.command = replace(self.command, x=x, y=y)

    def key(self, index: int, down: bool) -> None:
        self.command = replace(self.command, pressed=down, press=index)


CLOCK_MS = 10_000.0  # Capture clocks do not start at the chart's zero.


def _look(perception: Perception, game: Game, now: float, at: float) -> Sight:
    return perception.look(game.frame(now), at)


def play(case: Case, rig: Rig) -> dict:
    """Let the policy play one case and return the judged result."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rhythm = Rhythm(by_notes=rig.rhythm == "notes")
    flashlight = "FL" in split_mods(case.mods)
    eyes = load_eyes(rig.checkpoint, rig.rings, rig.device)
    tracking = FLASHLIGHT if flashlight else None
    perception = Perception(eyes, rhythm, tracking)
    timing = Timing(lead_ms=rig.lead_ms, finds_lead=True)
    pilot = Pilot(Controller(timing, sweeps=flashlight))
    hands = _Hands()
    performer = Performer(hands)
    table = Table.set_up(case, rig)
    chart, game = table.chart, table.game
    rng = np.random.default_rng(rig.seed)
    start = chart.objects[0].start_ms - chart.preempt_ms - 300
    until = chart.objects[-1].end_ms + 400
    next_frame, pending, presses = start, deque(), 0
    arrival = start + CLOCK_MS
    for now in np.arange(start, until, 1.0):
        if now >= next_frame:
            if table.sound:
                times, strengths = table.sound.until(now)
                perception.listen(times + CLOCK_MS, strengths)
            captured = now + rig.screen_ms + CLOCK_MS
            waited = rng.uniform(0, rig.wait_ms)
            allowed = waited + rig.think_ms + 2 * rig.think_jitter_ms
            look = partial(_look, perception, game, now, captured)
            schedule = pilot.plan(captured, look, allowed)
            thought = rng.normal(rig.think_ms, rig.think_jitter_ms)
            arrival = max(arrival, captured + waited + thought)
            pending.append((arrival, schedule))
            gap = 1000 / rig.fps + rng.normal(0, rig.jitter_ms)
            next_frame += max(2.0, gap)
        while pending and pending[0][0] <= now + CLOCK_MS:
            performer.take(pending.popleft()[1])
        performer.act(now + CLOCK_MS)
        game.act(now, hands.command)
        if table.sound and len(performer.late_ms) > presses:
            presses = len(performer.late_ms)
            table.sound.hit(now)
    return {
        "case": case.name,
        **game.report(),
        "given_up": len(pilot.controller.given_up),
        "lead_ms": pilot.controller.lead_ms,
        "beat_trusted": perception.rhythm.trusted,
    }


def _play_job(job: tuple[Case, Rig]) -> dict:
    return play(*job)


def sit(cases, rigs: list[Rig], workers: int) -> Iterator[tuple[Rig, dict]]:
    """Play every case on every rig, several at a time."""
    jobs = [(case, rig) for rig in rigs for case in cases]
    with worker_pool(workers) as pool:
        results = pool.map(_play_job, jobs)
        for (_, rig), result in zip(jobs, results, strict=True):
            yield rig, result
