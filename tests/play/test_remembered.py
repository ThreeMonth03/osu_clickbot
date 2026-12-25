import pytest

from osu_vision.play.remembered import recall_lead, remember_lead


def test_the_lead_survives_a_restart(tmp_path):
    path = tmp_path / "new folder/bot.json"
    assert recall_lead(path) == 0
    remember_lead(path, -7.0)
    assert recall_lead(path) == -7


@pytest.mark.parametrize(
    "text", ["", "[]", "{}", '{"lead_ms": null}', '{"lead_ms": 4000}', "3"]
)
def test_a_damaged_file_never_stops_the_player(tmp_path, text):
    path = tmp_path / "bot.json"
    path.write_text(text)
    assert recall_lead(path) == 0
