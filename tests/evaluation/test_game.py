import numpy as np
import pytest

from osu_vision.control.command import Command
from osu_vision.datasets.beatmap import (
    CIRCLE,
    SLIDER,
    SPINNER,
    Chart,
    HitObject,
)
from osu_vision.datasets.style import lab_style
from osu_vision.evaluation.exam import Case, Rig, Table
from osu_vision.evaluation.game import GREAT, MISS, OK, WAITING, Game


def game_of(*objects):
    chart = Chart("t", 4, 9, 8, list(objects))
    rng = np.random.default_rng(0)
    return Game(chart, lab_style(rng, chart), rng)


def circle(at, x=100.0):
    return HitObject(CIRCLE, x, 100, at, at)


def click(game, at, x=100.0, key=0):
    px, py = game.style.to_pixels((x, 100))
    game.act(at - 1, Command(px, py, False, key))
    game.act(at, Command(px, py, True, key))


@pytest.mark.parametrize(
    ("at", "result"), [(1000, GREAT), (1031, GREAT), (950, OK), (800, MISS)]
)
def test_presses_are_judged_by_their_error(at, result):
    game = game_of(circle(1000))
    click(game, at)
    assert game.results[0] == result


def test_much_too_early_and_empty_presses_change_nothing():
    game = game_of(circle(1000))
    click(game, 550)
    click(game, 1000, x=300)
    assert game.results[0] == WAITING
    assert game.empty_presses == 2


def test_a_note_never_pressed_is_missed_and_then_vanishes():
    game = game_of(circle(1000), circle(3000))
    shown = game.frame(1050)
    game.act(1130, Command(0, 0, False, 0))
    assert game.results[0] == MISS
    assert not np.array_equal(game.frame(1131), shown)


def test_note_lock_protects_the_earlier_note():
    game = game_of(circle(1000), circle(1100, x=300))
    click(game, 990, x=300)
    assert game.results.tolist() == [WAITING, WAITING]
    # Once its time has come, skipping the earlier note counts as a miss.
    click(game, 1080, x=300)
    assert game.results.tolist() == [MISS, GREAT]


def test_sliders_must_be_held():
    path = np.linspace([100, 100], [200, 100], 26).astype(np.float32)
    slider = HitObject(SLIDER, 100, 100, 1000, 1400, path=path)
    held, let_go = game_of(slider), game_of(slider)
    for game in (held, let_go):
        click(game, 1000)
    for now in range(1001, 1402):
        px, py = held.style.to_pixels(slider.position_at(now))
        held.act(now, Command(px, py, True, 0))
        let_go.act(now, Command(px, py, False, 0))
    assert held.report()["slider_held"] > 0.98
    assert let_go.report()["sliders_dropped"] == 1


def spin(turns_per_minute, *, back_and_forth=False, speed=1.0):
    """What a spinner of three seconds on the clock of the player is worth."""
    spinner = HitObject(SPINNER, 256, 192, 1000, 4000, True)
    chart = Chart("t", 4, 9, 5, [spinner], clock_rate=speed)
    rng = np.random.default_rng(0)
    game = Game(chart, lab_style(rng, chart), rng)
    for now in range(990, 4010):
        angle = 2 * np.pi * turns_per_minute * now / 60_000
        if back_and_forth:  # Half a turn there, half a turn back.
            angle = np.pi * abs((angle / np.pi) % 2 - 1)
        spot = 256 + 60 * np.cos(angle), 192 + 60 * np.sin(angle)
        game.act(now, Command(*game.style.to_pixels(spot), True, 0))
    return game.report()


def test_spinners_are_worth_what_was_turned():
    # OD 5 asks for 150 turns per minute: 7 whole ones in three seconds.
    assert spin(160)["great"] == 1
    assert spin(130)["ok"] == 1
    assert spin(110)["meh"] == 1
    assert spin(80)["miss"] == 1
    assert spin(80)["accuracy"] == 0


def test_only_whole_turns_count_on_a_spinner():
    assert spin(400, back_and_forth=True)["miss"] == 1


def test_a_faster_song_asks_for_the_same_turns_per_minute():
    assert spin(160, speed=1.5)["great"] == 1
    assert spin(80, speed=1.5)["miss"] == 1


def test_every_exam_is_the_same_for_everyone(tmp_path):
    case, rig = Case("mixed", "mixed"), Rig(tmp_path / "unused.pt")
    first, second = (Table.set_up(case, rig) for _ in range(2))
    assert np.array_equal(first.game.frame(5000), second.game.frame(5000))


@pytest.mark.parametrize(
    ("difficulty", "speed", "great_ms"),
    [(10, 1.0, 19.5), (10, 1.5, 13.0), (0, 0.75, 106.0)],
)
def test_speed_mods_change_the_hit_window_in_real_time(
    difficulty, speed, great_ms
):
    chart = Chart("t", 4, 9, difficulty, [circle(1000)], clock_rate=speed)
    for late, result in ((great_ms - 1, GREAT), (great_ms + 1, OK)):
        rng = np.random.default_rng(0)
        game = Game(chart, lab_style(rng, chart), rng)
        click(game, 1000 + late)
        assert game.results[0] == result


def test_the_flashlight_shrinks_with_the_combo_and_follows_the_cursor():
    chart = Chart("t", 4, 9, 8, [circle(1000), circle(9000)])
    rng = np.random.default_rng(0)
    game = Game(chart, lab_style(rng, chart), rng, flashlight=True)
    radii = []
    for game.combo in (0, 99, 100, 250):
        radii.append(game.light_radius)
    assert radii == [125.0, 125.0, 101.6, 78.1]
    for now in range(300):
        game.act(now, Command(30, 30, False, 0))
    game.interface.draw = lambda image: None  # Text stays lit with FL.
    lit = game.frame(300)
    assert not lit[150:, 200:].any()  # Far from the cursor all is dark.
