"""Read-only window discovery and DXGI output mapping. No input APIs."""

import ctypes
from ctypes import wintypes
from pathlib import Path

from osu_vision.capture.geometry import Display

# Fixed on purpose: no option may point capture at the original client.
LAB_EXE = Path.home() / "osu-ai-lab/lazer/osu!.exe"
user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
try:
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except AttributeError:
    user32.SetProcessDPIAware()
user32.GetForegroundWindow.restype = wintypes.HWND
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsIconic.argtypes = [wintypes.HWND]
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.ClientToScreen.argtypes = [
    wintypes.HWND,
    ctypes.POINTER(wintypes.POINT),
]
user32.GetWindowThreadProcessId.argtypes = [
    wintypes.HWND,
    ctypes.POINTER(wintypes.DWORD),
]
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


def process_path(pid):
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        raise OSError(f"Cannot inspect process {pid}")
    try:
        size = wintypes.DWORD(32768)
        name = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(
            handle, 0, name, ctypes.byref(size)
        ):
            raise OSError("Cannot read process executable")
        return Path(name.value)
    finally:
        kernel32.CloseHandle(handle)


def _corners(hwnd):
    """Client area in desktop pixels, or None when the window is gone."""
    rect = wintypes.RECT()
    point = wintypes.POINT(0, 0)
    if not user32.GetClientRect(
        hwnd, ctypes.byref(rect)
    ) or not user32.ClientToScreen(hwnd, ctypes.byref(point)):
        return None
    return point.x, point.y, point.x + rect.right, point.y + rect.bottom


def _is_lab_process(pid):
    try:
        return process_path(pid).resolve() == LAB_EXE.resolve()
    except OSError:
        return False


def _lab_window(hwnd, wanted_pid):
    """Return (pid, hwnd, region) for a visible lab window, else None."""
    if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return None
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if wanted_pid not in (None, pid.value) or not _is_lab_process(pid.value):
        return None
    region = _corners(hwnd)
    if region is None:
        return None
    left, top, right, bottom = region
    if right - left <= 100 or bottom - top <= 100:
        return None
    return pid.value, int(hwnd), region


def game_region(pid=None):
    """Find the one lab window; its executable path is always checked."""
    windows = []
    callback_type = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
    )

    def visit(hwnd, _):
        window = _lab_window(hwnd, pid)
        if window:
            windows.append(window)
        return True

    user32.EnumWindows(callback_type(visit), 0)
    if len(windows) != 1:
        raise RuntimeError(
            "Expected one visible, non-minimized isolated lab window; "
            f"found {len(windows)}"
        )
    return windows[0]


def foreground_is(hwnd):
    return int(user32.GetForegroundWindow() or 0) == hwnd


def client_region(hwnd):
    """Fast per-frame geometry check, after the process was verified."""
    if user32.IsIconic(hwnd):
        raise RuntimeError("Lab window is minimized")
    region = _corners(hwnd)
    if region is None:
        raise RuntimeError("Lab window is no longer available")
    return region


def displays():
    # The same enumeration as the pinned DXcam 0.3.0, for multi-GPU desktops.
    from dxcam.core.output import (  # pyright: ignore[reportMissingImports]
        Output,
    )
    from dxcam.util.io import (  # pyright: ignore[reportMissingImports]
        enum_dxgi_adapters,
        enum_dxgi_outputs,
    )

    result = []
    device_idx = 0
    for adapter in enum_dxgi_adapters():
        outputs = enum_dxgi_outputs(adapter)
        if not outputs:
            continue
        for output_idx, pointer in enumerate(outputs):
            output = Output(pointer)
            rect = output.desc.DesktopCoordinates
            if output.attached_to_desktop:
                result.append(
                    Display(
                        device_idx,
                        output_idx,
                        output.devicename,
                        (rect.left, rect.top, rect.right, rect.bottom),
                        output.rotation_angle,
                    )
                )
        device_idx += 1
    return result
