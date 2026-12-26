"""Where the project keeps its data, whatever directory calls it."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BEATMAPS = ROOT / "data/beatmaps"
CHARTS = ROOT / "data/charts"
CALIBRATION = ROOT / "data/calibration"
CAPTURED = ROOT / "data/captured"
LABELED = ROOT / "data/labeled"
MODELS = ROOT / "artifacts/models"
REPORTS = ROOT / "artifacts/reports"
PREVIEWS = ROOT / "artifacts/previews"
RUNS = ROOT / "artifacts/runs"
CHECKPOINTS = ROOT / "artifacts/checkpoints"
BOT_SETTINGS = ROOT / "artifacts/bot.json"

DETECTOR = MODELS / "detector_v12.pt"
RINGS = MODELS / "rings_v3.pt"


def in_project(path: Path) -> str:
    """Return the path as WSL sees it from the project root."""
    return path.relative_to(ROOT).as_posix()
