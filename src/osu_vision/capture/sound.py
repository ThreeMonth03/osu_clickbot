"""Hear one process on Windows and keep only its onset strengths. Read-only.

Uses process loopback, so other programs are never recorded, and turns every
packet into onset strengths at once: no audio is stored or sent. Times are
Windows QPC, the clock of the captured frames.
"""

from __future__ import annotations

import ctypes
import time
from ctypes import POINTER, byref, wintypes
from threading import Event, Lock, Thread
from typing import Any

import comtypes  # pyright: ignore[reportMissingImports] - Windows only
import numpy as np
from comtypes import (  # pyright: ignore[reportMissingImports]
    COMMETHOD,
    GUID,
    HRESULT,
    COMObject,
    IUnknown,
)

from osu_vision.perception.onsets import HOP_MS, RATE, OnsetMeter

LOOPBACK, CONVERT = 0x0002_0000, 0x8000_0000 | 0x0800_0000
SILENT = 0x2
BUFFER_100NS = 1_000_000
GAP_NS = 20_000_000  # A longer hole starts a new measurement.


class _Operation(IUnknown):
    _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
    _methods_ = (
        COMMETHOD(
            [],
            HRESULT,
            "GetActivateResult",
            (["out"], POINTER(ctypes.c_long), "result"),
            (["out"], POINTER(POINTER(IUnknown)), "client"),
        ),
    )


class _Handler(IUnknown):
    _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
    _methods_ = (
        COMMETHOD(
            [],
            HRESULT,
            "ActivateCompleted",
            (["in"], POINTER(_Operation), "operation"),
        ),
    )


class _Agile(IUnknown):
    """Marks the handler as callable from any thread."""

    _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")
    _methods_ = ()


class _WaveFormat(ctypes.Structure):
    _pack_ = 1
    _fields_ = (
        ("tag", wintypes.WORD),
        ("channels", wintypes.WORD),
        ("rate", wintypes.DWORD),
        ("bytes_per_second", wintypes.DWORD),
        ("block", wintypes.WORD),
        ("bits", wintypes.WORD),
        ("extra", wintypes.WORD),
    )


class _AudioClient(IUnknown):
    _iid_ = GUID("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
    _methods_ = (
        COMMETHOD(
            [],
            HRESULT,
            "Initialize",
            (["in"], wintypes.DWORD, "share_mode"),
            (["in"], wintypes.DWORD, "flags"),
            (["in"], ctypes.c_longlong, "buffer"),
            (["in"], ctypes.c_longlong, "period"),
            (["in"], POINTER(_WaveFormat), "format"),
            (["in"], ctypes.c_void_p, "session"),
        ),
        COMMETHOD([], HRESULT, "GetBufferSize"),
        COMMETHOD([], HRESULT, "GetStreamLatency"),
        COMMETHOD([], HRESULT, "GetCurrentPadding"),
        COMMETHOD([], HRESULT, "IsFormatSupported"),
        COMMETHOD([], HRESULT, "GetMixFormat"),
        COMMETHOD([], HRESULT, "GetDevicePeriod"),
        COMMETHOD([], HRESULT, "Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "SetEventHandle"),
        COMMETHOD(
            [],
            HRESULT,
            "GetService",
            (["in"], POINTER(GUID), "interface"),
            (["out"], POINTER(ctypes.c_void_p), "service"),
        ),
    )


class _CaptureClient(IUnknown):
    _iid_ = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
    _methods_ = (
        COMMETHOD(
            [],
            HRESULT,
            "GetBuffer",
            (["out"], POINTER(ctypes.c_void_p), "data"),
            (["out"], POINTER(ctypes.c_uint32), "frames"),
            (["out"], POINTER(wintypes.DWORD), "flags"),
            (["out"], POINTER(ctypes.c_uint64), "position"),
            (["out"], POINTER(ctypes.c_uint64), "qpc_100ns"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "ReleaseBuffer",
            (["in"], ctypes.c_uint32, "frames"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "GetNextPacketSize",
            (["out"], POINTER(ctypes.c_uint32), "frames"),
        ),
    )


class _Activation(ctypes.Structure):
    """AUDIOCLIENT_ACTIVATION_PARAMS for a process and its children."""

    _fields_ = (
        ("kind", wintypes.DWORD),
        ("pid", wintypes.DWORD),
        ("mode", wintypes.DWORD),
    )


class _Variant(ctypes.Structure):
    """A PROPVARIANT that holds a blob."""

    _fields_ = (
        ("kind", wintypes.WORD),
        ("reserved", wintypes.WORD * 3),
        ("size", wintypes.ULONG),
        ("data", ctypes.c_void_p),
    )


class _Completed(COMObject):
    _com_interfaces_ = (_Handler, _Agile)

    def __init__(self):
        super().__init__()
        self.ready = Event()

    def ActivateCompleted(self, operation):
        del operation
        self.ready.set()
        return 0


def _open(pid: int) -> Any:
    """Return an audio client that hears only this process."""
    activation = _Activation(1, pid, 0)
    variant = _Variant(
        65,
        (0, 0, 0),
        ctypes.sizeof(activation),
        ctypes.addressof(activation),
    )
    handler = _Completed()
    operation: Any = POINTER(_Operation)()
    activate = ctypes.windll.Mmdevapi.ActivateAudioInterfaceAsync
    activate.restype = HRESULT
    activate(
        ctypes.c_wchar_p("VAD\\Process_Loopback"),
        byref(_AudioClient._iid_),
        byref(variant),
        handler.QueryInterface(_Handler),
        byref(operation),
    )
    if not handler.ready.wait(5):
        raise RuntimeError("Process loopback did not answer")
    result, unknown = operation.GetActivateResult()
    if result != 0:
        raise OSError(f"Process loopback refused: {result & 0xFFFFFFFF:#x}")
    client = unknown.QueryInterface(_AudioClient)
    layout = _WaveFormat(1, 1, RATE, RATE * 2, 2, 16, 0)
    flags = LOOPBACK | CONVERT
    client.Initialize(0, flags, BUFFER_100NS, 0, byref(layout), None)
    return client


class SoundReader:
    """Collect (QPC nanoseconds, onset strength) pairs in the background."""

    def __init__(self, pid: int):
        self.pid = pid
        self.error: str | None = None
        self.packets = 0
        self._pairs: list[tuple[int, float]] = []
        self._lock, self._stop = Lock(), Event()
        self._meter, self._until_ns = OnsetMeter(), 0
        self._thread = Thread(target=self._run, daemon=True)

    def __enter__(self) -> SoundReader:
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    def take(self) -> list[tuple[int, float]]:
        """Return everything heard since the last call."""
        with self._lock:
            pairs, self._pairs = self._pairs, []
        return pairs

    def _run(self):
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        try:
            self._listen()
        except (OSError, RuntimeError) as error:
            # Sound only sharpens the timing; go on without it.
            self.error = str(error)
        finally:
            comtypes.CoUninitialize()

    def _listen(self):
        client = _open(self.pid)
        pointer = client.GetService(byref(_CaptureClient._iid_))
        capture: Any = ctypes.cast(pointer, POINTER(_CaptureClient))
        client.Start()
        try:
            while not self._stop.is_set():
                if capture.GetNextPacketSize() == 0:
                    time.sleep(0.003)
                    continue
                data, frames, flags, _, qpc = capture.GetBuffer()
                samples = np.zeros(frames, np.float32)
                if not flags & SILENT:
                    raw = ctypes.string_at(data, frames * 2)
                    samples += np.frombuffer(raw, np.int16) / 32768
                capture.ReleaseBuffer(frames)
                self._measure(samples, qpc * 100)
        finally:
            client.Stop()

    def _measure(self, samples: np.ndarray, start_ns: int):
        self.packets += 1
        if abs(start_ns - self._until_ns) > GAP_NS:
            self._meter = OnsetMeter()
        self._until_ns = start_ns + int(len(samples) / RATE * 1e9)
        # The meter keeps less than one hop for the next packet.
        strengths = self._meter.add(samples)
        newest = self._until_ns - self._meter.waiting_ms * 1e6
        step = HOP_MS * 1e6
        count = len(strengths)
        with self._lock:
            self._pairs += [
                (int(newest - (count - 1 - i) * step), strength)
                for i, strength in enumerate(strengths)
            ]
