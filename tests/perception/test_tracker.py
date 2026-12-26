import numpy as np
import pytest

from osu_vision.perception.reading import Detection
from osu_vision.perception.tracker import HitTracker, Tracking


def replay(
    hits, preempt, frame_ms=8.0, noise=0.0, until=2000, commit=40, drop=()
):
    """Feed ideal detections and return (planned hit, x) in commit order."""
    rng = np.random.default_rng(0)
    tracker, planned = HitTracker(), []
    for now in np.arange(0, until, frame_ms):
        heads = [
            Detection(x, y, 0.9, (t - now) / preempt + rng.normal(0, noise))
            for t, x, y in hits
            if 0 <= t - now < preempt * 0.8
            and not any(a < now < b for a, b in drop)
            # The network reports only the earliest object in each grid cell.
            and not any(now <= u < t and (x, y) == (p, q) for u, p, q in hits)
        ]
        for track in tracker.update(now, heads):
            if track.hit_ms - now <= commit:
                track.done_ms = now
                planned.append((track.hit_ms, track.x))
    return planned


@pytest.mark.parametrize("preempt", [300, 450, 1320])
def test_hit_times_do_not_need_a_known_approach_rate(preempt):
    hits = [(900, 50, 50), (1100, 150, 90), (1300, 60, 120)]
    planned = replay(hits, preempt, noise=0.01)
    assert [x for _, x in planned] == pytest.approx([50, 150, 60], abs=1)
    # 1% approach noise is a fixed share of the preempt time, not fixed ms.
    tolerance = 3 + 0.006 * preempt
    assert [t for t, _ in planned] == pytest.approx(
        [900, 1100, 1300], abs=tolerance
    )


def test_stacked_objects_are_clicked_separately():
    planned = replay([(900, 80, 80), (1000, 80, 80), (1100, 80, 80)], 600)
    assert [t for t, _ in planned] == pytest.approx([900, 1000, 1100], abs=8)


def test_short_detection_gap_still_commits_once():
    planned = replay([(900, 80, 80)], 600, drop=[(840, 1000)])
    assert len(planned) == 1
    assert planned[0][0] == pytest.approx(900, abs=5)


def test_a_note_that_vanished_is_not_pressed_again():
    # Hit by accident at 750; pressing at 900 would take the next one.
    assert replay([(900, 80, 80)], 600, drop=[(750, 1000)]) == []


def test_one_mistaken_sighting_far_ahead_is_forgotten():
    tracker = HitTracker()
    ready = []
    for now in range(0, 900, 8):
        heads = [Detection(50, 50, 0.9, (900 - now) / 1200)]
        if 200 <= now < 232:
            heads.append(Detection(200, 90, 0.9, (1100 - now) / 1200))
        ready = tracker.update(now, heads)
    assert [round(t.x) for t in ready] == [50]


def fading(hits, preempt, hidden=True, until=2000):
    """Notes drawn with HD: gone for the last 40% of their time."""
    tracker, planned = HitTracker(), []
    for now in np.arange(0, until, 8.0):
        heads = [
            Detection(x, y, 0.9, (t - now) / preempt, hidden=hidden)
            for t, x, y in hits
            if 0.4 * preempt <= t - now < preempt * 0.85
        ]
        for track in tracker.update(now, heads):
            if track.hit_ms <= now:
                track.done_ms = now
                planned.append((now, track.x))
    return planned


def test_hidden_notes_are_pressed_after_they_vanished():
    notes = [(900, 50, 50), (1100, 150, 90), (1300, 60, 120)]
    planned = fading(notes, 600)
    assert [x for _, x in planned] == pytest.approx([50, 150, 60])
    assert [t for t, _ in planned] == pytest.approx([900, 1100, 1300], abs=12)


def test_ordinary_notes_that_vanish_early_are_not_pressed():
    assert fading([(900, 50, 50)], 600, hidden=False) == []


def test_flashlight_notes_are_remembered_in_the_dark():
    def pressed(tracking):
        tracker, times = HitTracker(tracking), []
        for now in np.arange(0, 1200, 8.0):
            lit = 400 <= now < 480
            head = Detection(80, 80, 0.9, (900 - now) / 600)
            for track in tracker.update(now, [head] if lit else []):
                if track.hit_ms <= now:
                    track.done_ms = now
                    times.append(now)
        return times

    assert pressed(Tracking(remember_after=4)) == pytest.approx([900], abs=30)
    assert pressed(None) == []


def test_a_note_that_still_stands_is_pressed_again():
    tracker, presses = HitTracker(), []
    for now in np.arange(0, 1100, 8.0):
        ahead = max(0.0, 900 - now)
        heads = [Detection(80, 80, 0.9, ahead / 600)] if ahead < 500 else []
        for track in tracker.update(now, heads):
            if track.hit_ms <= now:
                track.done_ms = now
                presses.append(now)
    assert len(presses) == Tracking().attempts
    assert np.diff(presses).min() > Tracking().leaving_ms


def test_wrong_rate_from_one_long_mistake_does_not_last():
    """A resting cursor once looked like a note that closed very slowly."""
    tracker, planned = HitTracker(), []
    notes = [(3000 + 250 * i, 60 + 40 * (i % 3), 90) for i in range(8)]
    for now in np.arange(0, 5200, 8.0):
        heads = [
            Detection(x, y, 0.9, (t - now) / 555)
            for t, x, y in notes
            if 0 <= t - now < 450
        ]
        if now < 1500:
            heads.append(Detection(200, 150, 0.5, 0.9 - now / 2300))
        for track in tracker.update(now, heads):
            if track.hit_ms <= now:
                track.done_ms = now
                planned.append((now, track.x))
    hits = [t for t, x in planned if x < 180]
    assert hits[-6:] == pytest.approx([t for t, _, _ in notes[-6:]], abs=12)


def test_hidden_notes_use_the_rate_of_the_one_note_seen_to_the_end():
    """HD readings are pulled together, which makes the approach look slow."""
    preempt, notes = 750, [(900 + 300 * i, 40 + 30 * i, 90) for i in range(6)]
    tracker, planned = HitTracker(), []
    for now in np.arange(0, 2600, 8.0):
        heads = []
        for number, (hit, x, y) in enumerate(notes):
            left = (hit - now) / preempt
            if number == 0 and 0 <= left < 0.9:
                heads.append(Detection(x, y, 0.9, left))
            elif number and 0.4 < left < 0.9:
                flat = 0.45 + 0.85 * (left - 0.45)
                heads.append(Detection(x, y, 0.9, flat, hidden=True))
        for track in tracker.update(now, heads):
            if track.hit_ms <= now:
                track.done_ms = now
                planned.append(now)
    assert tracker.rate == pytest.approx(1 / preempt, rel=0.02)
    late = np.array(planned) - [hit for hit, _, _ in notes]
    assert np.abs(late).max() < 40  # It was 80 with the slopes of HD notes.


def test_many_hidden_notes_overrule_one_wrong_first_reading():
    first, preempt, wrong = 900, 555, 800
    hits = [1100 + 200 * i for i in range(24)]

    def heads_at(now):
        left = (first - now) / wrong
        whole = Detection(40, 60, 0.9, left, radius=16.0)
        shown = [whole] if 0 <= left < 0.9 else []
        for number, hit in enumerate(hits):
            shown += hidden_note(now, hit, 60 + 45 * (number % 5), preempt)
        return shown

    _, tracker = play(heads_at, hits[-1])
    assert tracker.rate == pytest.approx(1 / preempt, rel=0.03)


def test_a_ring_crossing_the_first_note_does_not_change_the_rate():
    # Only the first note shows its ring to the end with HD, and for a while
    # its readings are of the note beside it.
    tracker, preempt = HitTracker(), 1800
    for now in range(0, 1750, 8):
        left = (1750 - now) / preempt
        crossed = 0.6 < left < 0.72
        tracker.update(now, [Detection(50, 50, 0.9, left + 0.06 * crossed)])
    assert tracker.rate * preempt == pytest.approx(1, abs=0.005)


def test_the_flash_of_a_hidden_hit_is_not_pressed_again():
    tracker, presses = HitTracker(), []
    for now in np.arange(0, 1200, 8.0):
        left = (900 - now) / 600
        flash = 0 <= now - 900 < 120
        seen = 0.4 < left < 0.9
        reading = left if seen else 0.0
        head = Detection(80, 80, 0.9, reading, hidden=True)
        for track in tracker.update(now, [head] if seen or flash else []):
            if track.hit_ms <= now:
                track.done_ms = now
                presses.append(now)
    assert presses == pytest.approx([900], abs=12)


def test_what_only_flashed_up_is_no_hidden_note():
    """Real notes with HD can be watched for much longer than that."""
    tracker = HitTracker()
    for now in np.arange(0, 700, 8.0):
        heads = [Detection(150, 90, 0.9, (900 - now) / 600, hidden=True)]
        if 300 <= now < 340:
            heads.append(Detection(60, 60, 0.9, 0.6, hidden=True))
        ready = tracker.update(now, heads if (900 - now) / 600 > 0.4 else [])
    assert [round(track.x) for track in ready] == [150]


def test_a_hidden_note_that_was_read_as_two_is_pressed_once():
    """One press too many shifts every later press of a stream."""
    assert len(fading([(900, 80, 80), (936, 84, 80)], 600)) == 1


def test_every_note_of_a_very_tight_stream_is_pressed():
    """The next note, 2 pixels on, once passed for the one just pressed."""
    notes = [(900 + 66 * i, 60 + 1.4 * i, 60 + 1.4 * i) for i in range(6)]
    tracker, presses = HitTracker(), []
    for now in np.arange(0, 1500, 8.0):
        # Notes this close hide each other: only the next one is seen, and
        # its circle, drawn among the others, reads smaller than it is.
        ahead = [(t - now, x, y) for t, x, y in notes if t >= now][:1]
        heads = [
            Detection(x, y, 0.9, left / 450 * (0.6 if x > 61 else 1), 0.04)
            for left, x, y in ahead
            if left < 380
        ]
        for track in tracker.update(now, heads):
            if track.hit_ms <= now + 8:
                track.done_ms = now
                presses.append(now)
    assert presses == pytest.approx([t for t, _, _ in notes], abs=30)


def test_a_remembered_note_is_dropped_when_the_light_shows_it_is_gone():
    tracker = HitTracker(Tracking(remember_after=4))
    ready = []
    for now in np.arange(0, 700, 8.0):
        heads = [Detection(86, 80, 0.9, (1300 - now) / 1000)]
        if now < 200:  # A mistake right beside a note that stays in view.
            heads.append(Detection(78, 80, 0.9, (1000 - now) / 1000))
        ready = tracker.update(now, heads)
    assert [round(track.x) for track in ready] == [86]


def test_a_single_hidden_sighting_is_forgotten():
    """It has no hit time, so nothing would ever call it overdue."""
    tracker = HitTracker()
    tracker.update(0.0, [Detection(80, 80, 0.9, 0.5, hidden=True)])
    for now in np.arange(8, 1000, 8.0):
        tracker.update(now, [])
    assert tracker.tracks == []


def play(heads_at, until, frame_ms=8.0):
    """Press what is due, and return the presses and the tracker."""
    tracker, presses = HitTracker(), []
    for now in np.arange(0, until, frame_ms):
        for track in tracker.update(now, heads_at(now)):
            if track.due_ms <= now:
                track.done_ms = now
                presses.append((now, track.x))
    return presses, tracker


def hidden_note(now, hit, x, preempt=450, radius=16.0):
    """One note with HD, as long as it can be read."""
    left = (hit - now) / preempt
    if not 0.4 < left < 0.9:
        return []
    return [Detection(x, 90, 0.9, left, hidden=True, radius=radius)]


def test_a_spinner_that_looks_like_a_slow_note_does_not_change_the_rate():
    hits = [(500 + 300 * i, 40 + 20 * i) for i in range(3)]
    later = [(3500 + 300 * i, 40 + 20 * i) for i in range(3)]

    def heads(now):
        first = 400 - now  # Only the first note keeps its ring with HD.
        seen = [Detection(20, 90, 0.9, first / 450)] if first > 0 else []
        if 1500 < now < 2300:  # The middle of the spinner, half as large.
            seen.append(Detection(128, 96, 0.5, (2300 - now) / 900, radius=8))
        notes = (hidden_note(now, *hit) for hit in [*hits, *later])
        return [*seen, *(head for note in notes for head in note)]

    presses, tracker = play(heads, 4600)
    assert tracker.rate * 450 == pytest.approx(1, abs=0.02)
    assert [round(x) for _, x in presses[-3:]] == [40, 60, 80]
    late = [
        now - hit
        for (now, _), (hit, _) in zip(presses[-3:], later, strict=True)
    ]
    assert np.abs(late).max() < 20


def test_the_flash_after_a_hit_is_no_hidden_note():
    hits = [(500 + 300 * i, 40 + 30 * i) for i in range(6)]

    def heads(now):
        seen = [head for hit in hits for head in hidden_note(now, *hit)]
        # The first three notes show how large the notes of this map are.
        flash = [x for hit, x in hits[3:] if 20 < now - hit < 110]
        # It grows beyond the note and does not come any closer.
        return seen + [
            Detection(x + 9, 90, 0.5, 0.5, hidden=True, radius=17.5)
            for x in flash
        ]

    presses, _ = play(heads, 2600)
    assert [round(x) for _, x in presses] == [40, 70, 100, 130, 160, 190]


@pytest.mark.parametrize(("radius", "pressed"), [(4.8, 1), (18.0, 0)])
def test_only_a_note_as_small_as_the_cursor_is_hidden_by_it(radius, pressed):
    def heads(now):
        if now > 830:  # The cursor came 70 ms early and waits there.
            return []
        return [Detection(80, 80, 0.9, (900 - now) / 750, radius=radius)]

    presses, _ = play(heads, 1200)
    assert len(presses) == pressed


def test_the_next_hidden_note_does_not_take_over_the_one_before_it():
    first = [(500 + 300 * i, 200) for i in range(3)]
    pairs = [
        (start + late, 40 + late / 35)
        for start in (2000, 2600, 3200)
        for late in (0, 70)
    ]

    def heads(now):
        seen = [head for hit in first for head in hidden_note(now, *hit)]
        # Two notes this close show as one: the first, until HD hides it.
        close = [hidden_note(now, *hit) for hit in pairs]
        return seen + next((note for note in close if note), [])

    presses, _ = play(heads, 3600)
    times = [now for now, x in presses if x < 100]
    assert len(times) == len(pairs)
    assert np.abs(np.subtract(times, [hit for hit, _ in pairs])).max() < 20


def test_a_note_that_was_found_late_is_still_pressed():
    """Its circle has closed after two readings; then it only stands there."""
    tracker, pressed = HitTracker(), []
    for now in np.arange(0, 1000, 8.0):  # Others tell the approach rate.
        heads = [Detection(200, 90, 0.9, max(0.0, 700 - now) / 450)]
        for track in tracker.update(now, heads if 300 < now < 700 else []):
            if track.due_ms <= now:
                track.done_ms = now
        if now > 984 - 8:
            break
    for now, approach in ((1000, 0.05), (1020, 0.01), (1040, 0.0), (1062, 0)):
        ready = tracker.update(now, [Detection(80, 80, 0.9, approach)])
        pressed += [now for track in ready if track.x == 80]
    assert pressed and pressed[0] <= 1040


def test_the_edge_of_a_new_note_is_not_taken_for_its_ring():
    tracker, pressed = HitTracker(), []
    for now in np.arange(0, 700, 20.0):  # Others tell the approach rate.
        heads = [Detection(200, 90, 0.9, max(0.0, 700 - now) / 450)]
        for track in tracker.update(now, heads if now > 300 else []):
            track.done_ms = now if track.due_ms <= now else None
    for now in np.arange(1000, 1080, 20.0):
        heads = [Detection(80, 80, 0.9, near) for near in (-0.03, 0.9)]
        heads[1] = Detection(80, 80, 0.9, (1400 - now) / 450)
        pressed += [
            now for track in tracker.update(now, heads) if track.due_ms < 1100
        ]
    assert pressed == []


def test_one_note_with_two_tracks_is_pressed_once():
    tracker, presses = HitTracker(), []
    for now in np.arange(400, 960, 20.0):
        heads = [Detection(80, 80, 0.9, max(0.0, 900 - now) / 450)]
        if now > 800:  # Read a little beside its place for the last time.
            heads = [Detection(80, 86.5, 0.9, max(0.0, 902 - now) / 450)]
        for track in tracker.update(now, heads if now < 905 else []):
            if track.due_ms <= now + 20:
                track.done_ms = max(now, track.due_ms)
                presses.append(now)
    assert len(presses) == 1


def test_two_notes_left_standing_in_a_row_are_noticed_early():
    """In a stream there is no time to wait longer after each press."""
    tracker, seen_again = HitTracker(), []
    dues = [900, 966, 1032]
    for now in np.arange(500, 1100, 11.0):
        heads = [
            Detection(80 + 9 * n, 80, 0.9, max(0.0, due - now) / 450)
            for n, due in enumerate(dues)
            if due - 420 < now < due + 66  # Each is hit by the press after.
        ]
        for track in tracker.update(now, heads):
            if track.attempts > 1:
                seen_again.append((now, track.due_ms))
            elif track.due_ms <= now:
                track.done_ms = now
    late = [now - due for now, due in seen_again if due > 950]
    assert late and min(late) < Tracking().leaving_ms
