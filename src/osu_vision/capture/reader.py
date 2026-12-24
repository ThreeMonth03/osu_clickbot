"""Keep only the newest captured frame while the consumer is busy."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class LatestFrame:
    """Read a DXcam camera on its own thread; `pair` is (frame, stamp_s)."""

    def __init__(
        self, camera, on_read: Callable[[float, int], None] | None = None
    ):
        self.pair = None
        self._camera = camera
        self._on_read = on_read
        self._failure: str | None = None
        self._quitting = threading.Event()
        self._worker = threading.Thread(target=self._read, daemon=True)

    def start(self) -> None:
        self._worker.start()

    def newer_than(self, stamp: float | None):
        """Return the newest pair, or None if it was already consumed."""
        if self._failure:
            raise RuntimeError(self._failure)
        pair = self.pair
        return None if pair is None or pair[1] == stamp else pair

    def ask_to_stop(self) -> None:
        self._quitting.set()

    def join(self) -> None:
        if self._worker.is_alive():
            self._worker.join(timeout=2)

    def _read(self):
        try:
            while not self._quitting.is_set():
                pair = self._camera.get_latest_frame(with_timestamp=True)
                if pair is None:
                    self._quitting.wait(0.001)
                    continue
                self.pair = pair
                if self._on_read:
                    self._on_read(pair[1], time.perf_counter_ns())
        except Exception as error:  # noqa: BLE001 - handed to the consumer
            self._failure = str(error) or type(error).__name__
