import pytest

from osu_vision.play.remembered import Delay, recall_delay, remember_delay


def test_the_delay_survives_a_restart(tmp_path):
    path = tmp_path / "new folder/bot.json"
    assert recall_delay(path) == Delay()
    remember_delay(path, Delay(23.5, -7.0))
    assert recall_delay(path) == Delay(23.5, -7.0)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[]",
        "{}",
        '{"lead_ms": null, "shift_ms": 0}',
        '{"lead_ms": 4000, "shift_ms": 0}',
        '{"lead_ms": 5}',  # As older versions wrote it.
        "3",
    ],
)
def test_a_damaged_file_never_stops_the_player(tmp_path, text):
    path = tmp_path / "bot.json"
    path.write_text(text)
    assert recall_delay(path) == Delay()
