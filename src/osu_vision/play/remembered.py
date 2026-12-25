"""What the player remembers from one start to the next."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

# Pictures were 17 ms old in the first real plays, and keys take time as well.
TYPICAL_DELAY_MS = 20.0
MOST_MS = 60.0  # More is a mistake, not a delay.


@dataclass(frozen=True)
class Delay:
    """How early to press."""

    lead_ms: float = TYPICAL_DELAY_MS  # As it was found in the latest play.
    shift_ms: float = 0.0  # As the operator wants it on top of that.


def recall_delay(path: Path) -> Delay:
    """The delay of the latest play, or a typical one."""
    try:
        known = json.loads(path.read_text())
        delay = Delay(float(known["lead_ms"]), float(known["shift_ms"]))
    except (OSError, ValueError, KeyError, TypeError):
        return Delay()
    usable = max(abs(delay.lead_ms), abs(delay.shift_ms)) <= MOST_MS
    return delay if usable else Delay()


def remember_delay(path: Path, delay: Delay) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(delay)))
