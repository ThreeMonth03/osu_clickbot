"""The only place that sends input. Windows only.

Positions are absolute desktop pixels. In lazer, turn off the high precision
mouse, so that the game takes them as they are.
"""

import ctypes
from ctypes import wintypes

from osu_vision.play.performer import Stage

user32 = ctypes.windll.user32
SCAN_CODES = 0x2C, 0x2D  # Z and X, the default keys of the game.
# The game itself uses F1 to F3, F6 and F8 to F12 between maps.
ESCAPE, SHIFT, F4, F5, F7 = 0x1B, 0x10, 0x73, 0x74, 0x76
MOUSE, KEYBOARD = 0, 1
MOVE, ABSOLUTE, WHOLE_DESKTOP = 0x0001, 0x8000, 0x4000
KEY_UP, BY_SCAN_CODE = 0x0002, 0x0008
DESKTOP_METRICS = 76, 77, 78, 79  # Left, top, width and height.


class _Mouse(ctypes.Structure):
    _fields_ = (
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouse_data", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra", ctypes.c_size_t),
    )


class _Keyboard(ctypes.Structure):
    _fields_ = (
        ("virtual_key", wintypes.WORD),
        ("scan_code", wintypes.WORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra", ctypes.c_size_t),
    )


class _Either(ctypes.Union):
    _fields_ = (("mouse", _Mouse), ("keyboard", _Keyboard))


class _Input(ctypes.Structure):
    _fields_ = (("kind", wintypes.DWORD), ("either", _Either))


user32.SendInput.argtypes = [
    wintypes.UINT,
    ctypes.POINTER(_Input),
    ctypes.c_int,
]
user32.SendInput.restype = wintypes.UINT
user32.GetAsyncKeyState.restype = wintypes.SHORT


def _send(event: _Input) -> None:
    if user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
        raise OSError("Windows refused the input")


def is_down(virtual_key: int) -> bool:
    """Whether a key is held at this moment, whatever window has the focus."""
    return bool(user32.GetAsyncKeyState(virtual_key) & 0x8000)


class WindowsHands:
    """The real mouse and the two keys, for one playfield on the desktop."""

    def __init__(self, stage: Stage):
        self._stage = stage
        self._desktop = tuple(map(user32.GetSystemMetrics, DESKTOP_METRICS))
        self._spot: tuple[int, int] | None = None

    def move(self, x: float, y: float) -> None:
        spot = self._stage.place(x, y)
        if spot == self._spot:
            return
        self._spot = spot
        left, top, width, height = self._desktop
        # Windows counts 65536 steps across the desktop; aim at pixel centres.
        across = ((spot[0] - left) * 65536 + 32768) // width
        down = ((spot[1] - top) * 65536 + 32768) // height
        event = _Input(kind=MOUSE)
        event.either.mouse = _Mouse(
            dx=across, dy=down, flags=MOVE | ABSOLUTE | WHOLE_DESKTOP
        )
        _send(event)

    def key(self, index: int, down: bool) -> None:
        event = _Input(kind=KEYBOARD)
        event.either.keyboard = _Keyboard(
            scan_code=SCAN_CODES[index],
            flags=BY_SCAN_CODE | (0 if down else KEY_UP),
        )
        _send(event)
