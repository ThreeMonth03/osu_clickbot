"""Find the isolated client on screen and refuse to capture anything else."""

from __future__ import annotations

import time
from dataclasses import dataclass

from osu_vision.capture.geometry import (
    Display,
    Region,
    centred,
    playfield_region,
    relative_region,
)
from osu_vision.capture.windows import (
    LAB_EXE,
    client_region,
    displays,
    foreground_is,
    game_region,
)


@dataclass(frozen=True)
class Target:
    """One verified window; regions are physical desktop pixels."""

    pid: int
    hwnd: int
    client: Region
    region: Region
    output_region: Region
    display: Display

    def as_dict(self) -> dict:
        return {
            "pid": self.pid,
            "hwnd": self.hwnd,
            "executable": str(LAB_EXE),
            "client_region": self.client,
            "desktop_region": self.region,
            "output_region": self.output_region,
            "display": self.display.as_dict(),
        }

    def problem(self) -> str | None:
        """Name why capture must stop now, or None while it may continue."""
        if not foreground_is(self.hwnd):
            return "game_lost_foreground"
        if client_region(self.hwnd) != self.client:
            return "window_geometry_changed"
        return None

    def wait_for_foreground(self, seconds: float) -> None:
        """Desktop duplication sees every app, so insist on the game."""
        deadline = time.perf_counter() + seconds
        while not foreground_is(self.hwnd):
            if time.perf_counter() >= deadline:
                raise RuntimeError(
                    "The isolated osu window must be in the foreground; "
                    "capture refused"
                )
            time.sleep(0.1)


def find_target(
    pid: int | None = None,
    playfield: bool = True,
    size: tuple[int, int] | None = None,
) -> Target:
    """Locate the lab client; `size` replaces the crop by a centred box."""
    found_pid, hwnd, client = game_region(pid)
    region = playfield_region(client) if playfield else client
    if size:
        region = centred(region, *size)
    # A maximised window reaches a little over the edges of its display, so
    # only what is filmed has to be inside.
    display, output_region = relative_region(region, displays())
    return Target(found_pid, hwnd, client, region, output_region, display)
