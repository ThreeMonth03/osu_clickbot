"""Film one region of the desktop. Windows only."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import dxcam  # pyright: ignore[reportMissingImports] - Windows only

from osu_vision.capture.reader import LatestFrame
from osu_vision.capture.target import Target


def open_camera(target: Target, backend: str = "dxgi"):
    return dxcam.create(
        device_idx=target.display.device_idx,
        output_idx=target.display.output_idx,
        output_color="BGR",
        max_buffer_len=4,
        backend=backend,
    )


@contextmanager
def filming(target: Target, fps: int) -> Iterator[LatestFrame]:
    """Keep the newest frame of the target at hand."""
    camera = open_camera(target)
    reader = LatestFrame(camera)
    try:
        camera.start(
            region=target.output_region, target_fps=fps, video_mode=False
        )
        reader.start()
        yield reader
    finally:
        reader.ask_to_stop()
        camera.stop()
        reader.join()
        camera.release()
