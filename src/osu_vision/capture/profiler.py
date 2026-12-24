"""Timing hooks for the installed DXcam adapter. Diagnostics only.

The hooks stay inside the diagnostic process. All timestamps use Windows QPC.
"""

from __future__ import annotations

import importlib.metadata
import time
from functools import wraps


class CaptureProfiler:
    """Measure producer stages without changing ownership or scheduling."""

    def __init__(self, camera):
        self.camera = camera
        self.events = []
        self.produced = []
        self.originals = []

    def hook(self, owner, name: str, label: str, on_result=None) -> None:
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args, **kwargs):
            start = time.perf_counter_ns()
            result = original(*args, **kwargs)
            end = time.perf_counter_ns()
            self.events.append((label, start, end))
            if on_result is not None:
                on_result(result, end)
            return result

        self.originals.append((owner, name, original))
        setattr(owner, name, measured)

    def install(self) -> None:
        if importlib.metadata.version("dxcam") != "0.3.0":
            raise RuntimeError(
                "Revalidate profiling hooks before using another DXcam version"
            )
        camera = self.camera

        def acquired(result, end):
            if result:
                duplicator = camera._duplicator
                self.produced.append(
                    (
                        duplicator.latest_frame_time,
                        end,
                        getattr(duplicator, "accumulated_frames", 0),
                    )
                )

        self.hook(camera, "_acquire_new_frame", "acquire", acquired)
        self.hook(camera, "_copy_region_to_stage", "copy_and_release")
        self.hook(camera, "_process_staging_frame_into", "map_convert_unmap")
        self.hook(camera._stagesurf, "map", "map_gpu_to_cpu")
        self.hook(camera._stagesurf, "unmap", "unmap")
        self.hook(camera._duplicator, "release_frame", "release_frame")

    def restore(self) -> None:
        for owner, name, original in reversed(self.originals):
            setattr(owner, name, original)
