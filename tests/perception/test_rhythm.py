import numpy as np
import pytest

from osu_vision.perception.onsets import HOP_MS, RATE, OnsetMeter
from osu_vision.perception.rhythm import Rhythm
from osu_vision.perception.tracker import Track

BEAT_MS = 60_000 / 180


def played(note_times, sound_late_ms=30.0, seconds=20):
    """Hear a drum on every quarter and see some notes clearly."""
    rng, rhythm = np.random.default_rng(0), Rhythm()
    quarters = np.arange(0, seconds * 1000, BEAT_MS / 4) + sound_late_ms
    for time in np.arange(0, seconds * 1000, HOP_MS):
        near = np.abs(quarters - time).min() < HOP_MS / 2
        rhythm.beats.add(time, 1.0 if near else 0.05 * rng.random())
    for time in note_times:
        rhythm.judge(Track(0, 0, hit_ms=time, error_ms=2.0))
    rhythm.refresh()
    return rhythm


def test_beat_corrects_a_blurred_note_despite_an_unknown_delay():
    rhythm = played(BEAT_MS * np.arange(80, 119) / 2)
    assert rhythm.trusted
    true_ms = BEAT_MS * 60.25
    for error in (-15, 12):
        track = Track(0, 0, hit_ms=true_ms + error, error_ms=15.0)
        fixed = track.hit_ms + rhythm.nudge(track)
        assert abs(fixed - true_ms) < abs(error) / 2


def test_clear_notes_hardly_move():
    rhythm = played(BEAT_MS * np.arange(80, 119) / 2)
    track = Track(0, 0, hit_ms=BEAT_MS * 60 + 10, error_ms=1.0)
    assert abs(rhythm.nudge(track)) < 1.5


def test_notes_that_ignore_the_beat_switch_it_off():
    times = np.sort(np.random.default_rng(2).uniform(9000, 20_000, 40))
    rhythm = played(times)
    assert not rhythm.trusted
    assert rhythm.nudge(Track(0, 0, hit_ms=20_100, error_ms=20.0)) == 0


def test_meter_finds_clicks_in_any_packet_size():
    samples = np.zeros(RATE, np.float32)
    samples[RATE // 2 : RATE // 2 + 200] = 0.5
    whole = OnsetMeter().add(samples)
    meter, pieces = OnsetMeter(), []
    for part in np.array_split(samples, 77):
        pieces += meter.add(part)
    assert pieces == pytest.approx(whole)
    assert int(np.argmax(whole)) * HOP_MS == pytest.approx(500, abs=15)
