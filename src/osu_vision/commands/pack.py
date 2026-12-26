"""Pack the player into one folder that needs nothing else on Windows.

Run it with Windows Python: the folder gets a copy of that very runtime, so
nothing is downloaded.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import sysconfig
from pathlib import Path

from osu_vision.paths import DETECTOR, RINGS, ROOT

START = """@echo off
chcp 65001 >nul
title CircleSight
"%~dp0python\\python.exe" -s -E -X utf8 "%~dp0app\\scripts\\osu_lab.py" bot %*
pause
"""
# Parts of the runtime that the player never uses, a third of its size.
RUNTIME_WITHOUT = (
    "site-packages",
    "__pycache__",
    "tcl",
    "tk*.dll",
    "tcl*.dll",
    "_tkinter*",
    "include",
    "libs",
    "Scripts",
    "idlelib",
    "ensurepip",
    "pydoc_data",
    "venv",
)
PACKAGES_WITHOUT = (
    "__pycache__",
    "_virtualenv*",
    "opencv_videoio_ffmpeg*",  # Only reads and writes videos.
    "sympy*",  # ONNX Runtime needs it to change networks, not to run them.
    "mpmath*",  # And this only serves the one above.
)


def pack(
    output: Path, network: Path, rings: Path, runtime: Path, packages: Path
) -> list[Path]:
    """Fill a new folder; return what stands at its top."""
    # The bot looks for the names that this version of it expects.
    names = {
        network: DETECTOR.with_suffix(".onnx").name,
        network.with_suffix(".json"): DETECTOR.with_suffix(".json").name,
        rings: RINGS.with_suffix(".onnx").name,
        rings.with_suffix(".json"): RINGS.with_suffix(".json").name,
    }
    for path in names:
        if not path.is_file():
            raise FileNotFoundError(f"Run the export command first: {path}")
    output.mkdir(parents=True)  # Never write into something that exists.
    python, app = output / "python", output / "app"
    shutil.copytree(
        runtime, python, ignore=shutil.ignore_patterns(*RUNTIME_WITHOUT)
    )
    shutil.copytree(
        packages,
        python / "Lib/site-packages",
        ignore=shutil.ignore_patterns(*PACKAGES_WITHOUT),
    )
    shutil.copytree(
        ROOT / "src",
        app / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"),
    )
    (app / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/osu_lab.py", app / "scripts")
    models = app / DETECTOR.parent.relative_to(ROOT)
    models.mkdir(parents=True)
    for path, name in names.items():
        shutil.copy(path, models / name)
    guide = (ROOT / "docs/tool.md").read_text(encoding="utf-8")
    # Notepad opens a .txt with a double click, and wants to see a mark.
    (output / "使用說明.txt").write_text(guide, encoding="utf-8-sig")
    (output / "start.cmd").write_text(START, encoding="ascii", newline="\r\n")
    return sorted(output.iterdir())


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="osu_lab.py pack", description=__doc__
    )
    parser.add_argument("output", type=Path, help="A folder to create")
    parser.add_argument(
        "--network", type=Path, default=DETECTOR.with_suffix(".onnx")
    )
    parser.add_argument(
        "--rings", type=Path, default=RINGS.with_suffix(".onnx")
    )
    parser.add_argument("--zip", action="store_true", help="Also make a .zip")
    args = parser.parse_args(arguments)
    if sys.platform != "win32":
        parser.error("Run this with Windows Python, whose copy it packs")
    if args.output.exists():
        parser.error("Output exists; name a new folder")
    packages = Path(sysconfig.get_path("purelib"))
    runtime = Path(sys.base_prefix)
    for path in pack(args.output, args.network, args.rings, runtime, packages):
        print(path)
    if args.zip:
        folder = args.output.resolve()
        print(
            shutil.make_archive(str(folder), "zip", folder.parent, folder.name)
        )
