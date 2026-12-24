"""Capture geometry in physical pixels. Pure, so Linux can test it."""

from dataclasses import asdict, dataclass

Region = tuple[int, int, int, int]


@dataclass(frozen=True)
class Display:
    device_idx: int
    output_idx: int
    name: str
    rect: tuple[int, int, int, int]
    rotation: int = 0

    def as_dict(self):
        return asdict(self)


def relative_region(
    region: Region, displays: list[Display]
) -> tuple[Display, Region]:
    left, top, right, bottom = region
    if right <= left or bottom <= top:
        raise ValueError("Empty capture region")
    matches = [
        d
        for d in displays
        if d.rect[0] <= left < right <= d.rect[2]
        and d.rect[1] <= top < bottom <= d.rect[3]
    ]
    if len(matches) != 1:
        raise ValueError(
            "Game must be fully inside exactly one display; "
            "move it off the display boundary"
        )
    display = matches[0]
    x, y = display.rect[:2]
    return display, (left - x, top - y, right - x, bottom - y)


def playfield_region(client: Region, storyboard_shift=False) -> Region:
    """Default lazer 80% fitted 4:3 playfield, without custom layouts."""
    left, top, right, bottom = client
    scale = min((right - left) / 640, (bottom - top) / 480)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    if storyboard_shift:
        cy += 8 * scale
    return (
        round(cx - 256 * scale),
        round(cy - 192 * scale),
        round(cx + 256 * scale),
        round(cy + 192 * scale),
    )


def centred(region: Region, width: int, height: int) -> Region:
    x, y = (region[0] + region[2]) // 2, (region[1] + region[3]) // 2
    return (
        x - width // 2,
        y - height // 2,
        x + width // 2,
        y + height // 2,
    )
