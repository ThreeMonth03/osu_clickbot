"""What the player remembers from one start to the next."""

from __future__ import annotations

import json
from pathlib import Path

MOST_LEAD_MS = 60.0  # More is a mistake, not a delay.


def recall_lead(path: Path) -> float:
    """How early to press, or not at all when there is nothing usable."""
    try:
        lead_ms = float(json.loads(path.read_text())["lead_ms"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0
    return lead_ms if abs(lead_ms) <= MOST_LEAD_MS else 0.0


def remember_lead(path: Path, lead_ms: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lead_ms": lead_ms}))
