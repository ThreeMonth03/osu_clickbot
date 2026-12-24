"""Onset strengths of a song, for playing charts with sound offline.

Held-out charts use their own song. Practice charts have none, so a simple
drum track with the same tempo is made up for them.
"""

from __future__ import annotations

import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from osu_vision.perception.onsets import HOP_MS, RATE, OnsetMeter


@dataclass(frozen=True)
class Onsets:
    """Strengths in chart time, one every HOP_MS from `start_ms`."""

    start_ms: float
    strengths: np.ndarray

    def between(self, begin_ms: float, end_ms: float):
        """Times and strengths heard in a span of chart time."""
        first, last = (
            int(np.clip((t - self.start_ms) // HOP_MS, 0, len(self.strengths)))
            for t in (begin_ms, end_ms)
        )
        times = self.start_ms + HOP_MS * np.arange(first, last)
        return times, self.strengths[first:last]


def song_onsets(archive: Path) -> Onsets:
    """Decode the longest MP3 of a map with the local ffmpeg."""
    with zipfile.ZipFile(archive) as content:
        songs = [e for e in content.infolist() if e.filename.endswith(".mp3")]
        packed = content.read(max(songs, key=lambda e: e.file_size))
    command = ["ffmpeg", "-v", "error", "-f", "mp3", "-i", "pipe:0"]
    command += ["-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"]
    # The song goes in through a pipe; no part of it reaches the command line.
    decoded = subprocess.run(
        command, input=packed, capture_output=True, check=True, timeout=60
    )
    samples = np.frombuffer(decoded.stdout, np.float32)
    return Onsets(0.0, np.array(OnsetMeter().add(samples)))


def _hit(rng, seconds: float, pitch: float, noise: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    tone = np.sin(2 * np.pi * pitch * t) * (1 - noise)
    return (tone + noise * rng.normal(0, 1, len(t))) * np.exp(-t * 5 / seconds)


def _quarter(number: int, drums, rng) -> list[np.ndarray]:
    """What sounds on one quarter of a beat."""
    kick, snare, hat = drums
    sounds = []
    if number % 4 == 0:
        sounds.append(kick if number % 8 == 0 else snare)
    if number % 2 == 0 or rng.random() < 0.3:
        sounds.append(hat)
    if rng.random() < 0.35:
        pitch = 220 * 2 ** (rng.integers(0, 24) / 12)
        sounds.append(_hit(rng, 0.2, pitch, 0.0) * 0.5)
    return sounds


def drum_onsets(beat_ms: float, seconds: float, rng) -> Onsets:
    """Kick, snare, hats and a random melody on one steady beat."""
    lead_ms = 4000.0
    total = int((seconds * 1000 + 2 * lead_ms) / 1000 * RATE)
    song = rng.normal(0, 0.003, total)
    drums = (
        _hit(rng, 0.12, 60, 0.1),
        _hit(rng, 0.1, 190, 0.7),
        _hit(rng, 0.03, 6000, 0.9) * 0.4,
    )
    first = -int(lead_ms // beat_ms) * 4
    for quarter in range(first, int((seconds * 1000 + lead_ms) / beat_ms) * 4):
        at = int((quarter * beat_ms / 4 + lead_ms) / 1000 * RATE)
        for sound in _quarter(quarter, drums, rng):
            if 0 <= at < total - len(sound):
                song[at : at + len(sound)] += sound
    return Onsets(-lead_ms, np.array(OnsetMeter().add(song.astype("f4"))))
