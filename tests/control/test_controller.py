import numpy as np
import pytest

from osu_vision.control.controller import Aim, Controller, Timing
from osu_vision.control.motion import MotionLimits
from osu_vision.frame import CENTRE_X, CENTRE_Y, WAY_PX
from osu_vision.perception.perception import Sight
from osu_vision.perception.reading import Detection, Way
from osu_vision.perception.tracker import Track

LIMITS = MotionLimits()


def track(x, y, hit, slider=False, way=None):
    votes = 1 if slider or way else -1
    return Track(x, y, slider_votes=votes, hit_ms=hit, way=way)


def straight(to_the_end, turns=False):
    """The way of a slider on a line; the sign tells left from right."""
    side = 1 if to_the_end > 0 else -1
    steps = tuple(complex(side * min(px, abs(to_the_end))) for px in WAY_PX)
    return Way(steps, 1.0 if turns else -1.0, True)


def run(controller, tracks, until, ball_at=lambda now: [], spinning=False):
    history = []
    for now in range(until):
        if now % 8 == 0:
            controller.observe(now, Sight(tracks, ball_at(now), spinning))
        history.append(controller.command(now))
    return history


def assert_smooth(history):
    path = np.array([(c.x, c.y) for c in history])
    velocity = np.diff(path, axis=0)
    change = np.diff(velocity, axis=0)
    assert np.hypot(*velocity.T).max() <= LIMITS.speed_px_ms * 1.001
    assert np.hypot(*change.T).max() <= LIMITS.acceleration_px_ms2 * 1.001


def test_stream_gets_distinct_on_time_presses_at_each_target():
    notes = [track(40 + 20 * i, 60, 300 + 60 * i) for i in range(5)]
    controller = Controller()
    history = run(controller, notes, 700)
    assert [p.at_ms for p in controller.presses] == pytest.approx(
        [300 + 60 * i for i in range(5)], abs=1
    )
    for i, press in enumerate(controller.presses):
        assert (press.x, press.y) == pytest.approx((40 + 20 * i, 60), abs=3)
    pressed = [c.pressed for c in history]
    rises = [i for i in range(1, 700) if pressed[i] > pressed[i - 1]]
    assert len(rises) == 5
    assert history[rises[0]].key != history[rises[1]].key
    assert_smooth(history)


def test_a_key_let_go_for_a_note_stays_up_when_the_note_is_lost_again():
    first, second = track(100, 60, 100), track(105, 60, 167)
    controller = Controller()
    rises, down = [], False
    for now in range(220):
        # The second one is out of sight just as the key was let go for it.
        lost = 156 <= now < 164
        controller.observe(
            now, Sight([first] if lost else [first, second], [], False)
        )
        command = controller.command(now)
        if command.pressed and not down:
            rises.append(now)
        down = command.pressed
    assert rises == [100, 167]


def test_fast_jumps_arrive_without_teleporting():
    # 300 osu! pixels every 150 ms, back and forth. Rows differ, since two
    # simultaneous tracks at one place would be duplicates.
    notes = [
        track(60 + 150 * (i % 2), 50 + 12 * i, 300 + 150 * i) for i in range(6)
    ]
    controller = Controller()
    history = run(controller, notes, 1200)
    assert len(controller.presses) == 6
    for note, press in zip(notes, controller.presses, strict=True):
        assert press.at_ms == pytest.approx(note.hit_ms, abs=1)
        assert (press.x, press.y) == pytest.approx((note.x, note.y), abs=3)
    assert_smooth(history)


def test_target_beyond_the_limits_is_given_up_instead_of_clicked():
    late = track(250, 190, 10)  # 300 pixels away, seen 10 ms before the hit.
    controller = Controller()
    controller.motion.position = 5 + 5j
    history = run(controller, [late], 300)
    assert controller.presses == []
    assert controller.given_up == [late]
    assert_smooth(history)


class StrictGame:
    """A press hits the earliest note that still stands under the cursor."""

    def __init__(self, notes):
        self.standing, self.errors = list(notes), {}

    def stands(self, note):
        return any(note is other for other in self.standing)

    def press(self, press):
        for note in self.standing:
            if np.hypot(note.x - press.x, note.y - press.y) < 18:
                self.errors[note.hit_ms] = press.at_ms - note.hit_ms
                self.standing = [n for n in self.standing if n is not note]
                return


def play_stream(notes, seen, until=1600):
    """Show only the `seen` notes, and report again what was not hit."""
    controller, game = Controller(), StrictGame(notes)
    for now in range(until):
        for note in filter(game.stands, seen):
            # It takes a while to be sure, and for frames to arrive.
            if note.done and now - note.done_ms > 40 + 22:
                note.done_ms, note.attempts = None, note.attempts + 1
        if now % 8 == 0:
            controller.observe(now, Sight(seen, [], False))
        before = len(controller.presses)
        controller.command(now)
        for press in controller.presses[before:]:
            game.press(press)
    return game.errors, controller


def test_a_missed_note_does_not_shift_the_rest_of_a_tight_stream():
    notes = [track(40 + 16 * i, 60, 300 + 67 * i) for i in range(12)]
    errors, controller = play_stream(notes, seen=notes[1:])
    late = [abs(errors.get(note.hit_ms, 99)) > 20 for note in notes]
    assert sum(late) <= 4
    assert not any(late[4:])
    assert len(controller.presses) == 12  # One more than it knew about.


def test_nothing_is_pressed_twice_when_every_note_is_hit():
    notes = [track(40 + 16 * i, 60, 300 + 67 * i) for i in range(12)]
    errors, controller = play_stream(notes, seen=notes)
    assert max(map(abs, errors.values())) <= 1
    assert len(controller.presses) == 12


def test_lead_compensates_constant_latency():
    controller = Controller(Timing(lead_ms=12))
    run(controller, [track(50, 50, 300)], 400)
    assert controller.presses[0].at_ms == pytest.approx(288, abs=1)


def test_slider_is_held_and_followed_until_the_ball_disappears():
    def ball(now):
        if not 300 < now < 600:
            return []
        rolled = (now - 300) * 0.2
        way = straight(60 - rolled)
        return [Detection(60 + rolled, 80, 0.9, way=way)]

    notes = [track(60, 80, 300, way=straight(60))]
    history = run(Controller(), notes, 800, ball)
    assert all(history[now].pressed for now in range(302, 600))
    error = [
        abs(history[now].x - (60 + (now - 300) * 0.2))
        for now in range(360, 595)
    ]
    assert max(error) < 10  # It trails by half a radius on purpose.
    assert not history[700].pressed
    assert_smooth(history)


LEAD_MS, REACTION_MS, FRAME_MS = 17, 40, 25  # As measured in real play.


def play_live(notes, ball_at, until, blind=()):
    """Command with the delays of real play; times are those of the frames.

    A frame changes what the hands do only `REACTION_MS` later, and what they
    do shows `LEAD_MS` after that. The answer lists where the cursor shows.
    """
    controller, shown = Controller(Timing(lead_ms=LEAD_MS)), {}
    for now in range(until):
        frame_ms = now - REACTION_MS
        if frame_ms >= 0 and frame_ms % FRAME_MS == 0:
            unseen = frame_ms // FRAME_MS in blind
            balls = [] if unseen else ball_at(frame_ms)
            controller.observe(frame_ms, Sight(notes, balls, False))
        shown[now + LEAD_MS] = controller.command(now)
    return shown


def rises(shown):
    return [
        t
        for t in shown
        if t - 1 in shown and shown[t].pressed > shown[t - 1].pressed
    ]


@pytest.mark.parametrize("slides", [1, 2, 3])
def test_a_slider_is_kept_from_head_to_end_in_real_play(slides):
    start, one_way, speed = 300, 240, 0.35
    end = start + slides * one_way

    def ball(now):
        slide, since = divmod(now - start, one_way)
        returns = slide % 2 == 1
        away = speed * (one_way - since if returns else since)
        left = -away if returns else speed * one_way - away
        way = straight(left or 0.1, slide < slides - 1)
        spot = Detection(60 + away, 80, 1.0, way=way)
        return [spot] * (start < now < end)

    way = straight(speed * one_way, slides > 1)
    notes = [track(60, 80, start, way=way), track(220, 180, end + 200)]
    shown = play_live(notes, ball, end + 100, blind=(15, 19))
    follow = 2.4 * 18  # The radius of the follow circle.
    for now in range(start + 2, end - 36):
        (spot,) = ball(now)
        assert shown[now].pressed, now - start
        away = np.hypot(shown[now].x - spot.x, shown[now].y - spot.y)
        assert away < follow, now - start
    assert len(rises(shown)) == 1


@pytest.mark.parametrize("before", [0.2, 1.2])
def test_a_fast_slider_is_kept_whatever_came_before(before):
    """It lasts 90 ms, and its ball is first seen after about 60."""
    start, lasts, length = 500, 90, 90
    notes = [
        track(60, 60, 200, way=straight(120 * before)),
        track(60, 150, start, way=straight(length)),
        track(150, 60, start + 2 * lasts),
    ]

    def ball(now):
        found = []
        for y, begin, ms, speed in (
            (60, 200, 120, before),
            (150, start, lasts, length / lasts),
        ):
            rolled = speed * (now - begin)
            if begin < now < begin + ms:
                way = straight(speed * ms - rolled)
                found.append(Detection(60 + rolled, y, 1.0, way=way))
        return found

    shown = play_live(notes, ball, 700)
    for now in range(start + 2, start + lasts - 30):
        (spot,) = ball(now)
        assert shown[now].pressed, now - start
        away = np.hypot(shown[now].x - spot.x, shown[now].y - spot.y)
        assert away < 2.4 * 18, now - start
    assert len(rises(shown)) == 3


def test_the_cursor_waits_at_a_slider_until_its_ball_is_seen():
    """It used to set off for the next note, and to turn back at once."""
    notes = [track(60, 80, 300, slider=True), track(230, 180, 500)]
    shown = play_live(
        notes, lambda now: [Detection(60, 80, 1.0)] * (330 < now < 440), 520
    )
    for now in range(300, 400):
        assert np.hypot(shown[now].x - 60, shown[now].y - 80) < 9


def test_a_ball_nobody_expected_is_not_pressed_for_over_the_next_note():
    """The game would take the press for the next note, far too early."""
    notes = [track(60, 80, 300), track(75, 80, 520)]
    shown = play_live(
        notes, lambda now: [Detection(66, 80, 1.0)] * (300 < now < 450), 560
    )
    assert rises(shown) == pytest.approx([300, 520], abs=1)


def test_spinning_goes_on_between_two_frames():
    reaction_ms, frame_ms = 58, 38  # One frame in twenty takes this long.
    controller = Controller(Timing(lead_ms=LEAD_MS))
    pressed = []
    for now in range(400):
        if now >= reaction_ms and (now - reaction_ms) % frame_ms == 0:
            controller.observe(now - reaction_ms, Sight([], [], True))
        pressed.append(controller.command(now).pressed)
    assert all(pressed[reaction_ms:])


def test_spinner_rotates_around_the_centre_while_holding():
    history = run(Controller(), [], 700, spinning=True)
    turning = np.array(
        [(c.x - CENTRE_X, c.y - CENTRE_Y) for c in history[200:]]
    )
    angles = np.unwrap(np.arctan2(turning[:, 1], turning[:, 0]))
    assert abs(angles[-1] - angles[0]) > 6 * np.pi
    radius = np.hypot(*turning.T)
    assert radius == pytest.approx(Aim().spin_radius_px, abs=6)
    assert all(c.pressed for c in history[50:])
    assert_smooth(history)


def test_sweeping_covers_the_field_while_nothing_is_due():
    controller = Controller(sweeps=True)
    spots = np.array(
        [(c.x, c.y) for c in map(controller.command, range(3000))]
    )
    assert np.ptp(spots, axis=0) == pytest.approx([170, 124], abs=12)
    assert not controller.presses
