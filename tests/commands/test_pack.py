import re

import pytest

from osu_vision.commands.pack import pack
from osu_vision.paths import DETECTOR, RINGS


@pytest.fixture
def parts(tmp_path):
    """A runtime, its packages and an exported network, all made up."""
    for name in (
        "runtime/python.exe",
        "runtime/Lib/json/__init__.py",
        "runtime/Lib/site-packages/pip/__init__.py",
        "runtime/tcl/init.tcl",
        "packages/numpy/__init__.py",
        "packages/cv2/opencv_videoio_ffmpeg_64.dll",
        "packages/sympy/__init__.py",
        "packages/sympy-1.14.0.dist-info/METADATA",
        "models/any_name.onnx",
        "models/any_name.json",
        "models/another.onnx",
        "models/another.json",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    return (
        tmp_path / "models/any_name.onnx",
        tmp_path / "models/another.onnx",
        tmp_path / "runtime",
        tmp_path / "packages",
    )


def test_the_folder_holds_all_that_a_double_click_needs(tmp_path, parts):
    tool = tmp_path / "tool"
    pack(tool, *parts)
    start = (tool / "start.cmd").read_text()
    named = re.findall(r'"%~dp0([^"]+)"', start)
    assert len(named) == 2
    for path in named:
        assert (tool / path.replace("\\", "/")).is_file()
    # The bot looks for its network next to its own code.
    models = tool / "app/artifacts/models"
    assert (models / DETECTOR.with_suffix(".onnx").name).is_file()
    assert (models / DETECTOR.with_suffix(".json").name).is_file()
    assert (models / RINGS.with_suffix(".onnx").name).is_file()
    assert (models / RINGS.with_suffix(".json").name).is_file()
    assert (tool / "app/src/osu_vision/commands/bot.py").is_file()
    packages = tool / "python/Lib/site-packages"
    assert {path.name for path in packages.iterdir()} == {"cv2", "numpy"}


def test_what_the_player_never_uses_stays_out(tmp_path, parts):
    tool = tmp_path / "tool"
    pack(tool, *parts)
    names = {path.name for path in tool.rglob("*")}
    assert not names & {"init.tcl", "pip", "opencv_videoio_ffmpeg_64.dll"}


def test_nothing_is_written_into_an_existing_folder(tmp_path, parts):
    with pytest.raises(FileExistsError):
        pack(tmp_path / "runtime", *parts)
