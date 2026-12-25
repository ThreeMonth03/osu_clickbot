"""The real charts of this project, and what each of them may be used for.

`library.json` names every chart with its checksum. Training reads only the
training part and the exam only the exam parts; no song is in both. The goal
part is for real play alone: nothing here ever trains or tunes on it.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from osu_vision.datasets.beatmap import (
    LARGEST_CHART_BYTES,
    Chart,
    parse_chart,
)
from osu_vision.paths import CHARTS

TRAINING, EXAM = "train", "exam"
WORLD_CUP = "world cup"  # The pools of one year, with the mods they ask for.
SOURCE = "https://osu.direct/api/osu/{map}"  # Only the chart, no song.
PAUSE_S = 0.3  # Between two downloads: this is a free public service.


@dataclass(frozen=True)
class Entry:
    map: int
    md5: str
    stars: float
    name: str
    mods: str = ""

    @property
    def path(self) -> Path:
        return CHARTS / f"{self.map}.osu"


@cache
def entries(part: str) -> tuple[Entry, ...]:
    listed = json.loads(Path(__file__).with_name("library.json").read_text())
    return tuple(Entry(**entry) for entry in listed[part])


def read(entry: Entry) -> Chart:
    """Parse one downloaded chart."""
    if not entry.path.is_file():
        raise FileNotFoundError(
            f"Chart {entry.map} is missing; run the `charts` command first"
        )
    text = entry.path.read_text(encoding="utf-8-sig", errors="replace")
    chart = parse_chart(text, entry.name)
    if chart is None:
        raise ValueError(f"Chart {entry.map} is not an osu!standard chart")
    return chart


def draw(part: str, count: int, rng: np.random.Generator) -> list[Chart]:
    """Read a few charts of one part, chosen at random."""
    listed = entries(part)
    chosen = rng.choice(len(listed), min(count, len(listed)), replace=False)
    return [read(listed[index]) for index in chosen]


def _download(entry: Entry) -> bytes:
    request = urllib.request.Request(
        SOURCE.format(map=entry.map), headers={"User-Agent": "python-urllib"}
    )
    with urllib.request.urlopen(request, timeout=30) as answer:
        return answer.read(LARGEST_CHART_BYTES + 1)


def fetch(parts: tuple[str, ...]) -> Iterator[tuple[Entry, str]]:
    """Download what is missing; report "ok", or why a chart was refused."""
    CHARTS.mkdir(parents=True, exist_ok=True)
    for entry in (e for part in parts for e in entries(part)):
        if entry.path.is_file():
            continue
        try:
            content = _download(entry)
        except OSError as error:
            yield entry, f"download failed: {error}"
            continue
        # The checksum also covers the size and the text itself.
        if hashlib.md5(content, usedforsecurity=False).hexdigest() != (
            entry.md5
        ):
            yield entry, "the content does not match the listed checksum"
            continue
        entry.path.write_bytes(content)
        yield entry, "ok"
        time.sleep(PAUSE_S)
