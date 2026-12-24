import numpy as np
import torch

from osu_vision.frame import HEIGHT, WIDTH
from osu_vision.perception.detector import (
    ObjectDetector,
    Shape,
    save_detector,
)
from osu_vision.transport.planner import Planner
from osu_vision.transport.protocol import Shot


def test_planner_describes_a_note_and_forgets_it_when_overdue(tmp_path):
    """The live answer is built from tracks and never presses anything."""
    torch.manual_seed(0)
    model = ObjectDetector(Shape(widths=(4, 4, 4, 4, 4)))
    save_detector(tmp_path / "model.pt", model)
    planner = Planner(tmp_path / "model.pt", device="cpu")
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    reply = planner.predict(Shot(0, 1_000_000_000, 1_000_000_001, frame))
    assert reply["plan"] == []
    assert reply["prediction_kind"] == "object_plan_shadow"

    tracker = planner.perception.tracker
    tracker.update = lambda now, heads: tracker.tracks
    track = tracker_note(hit_ms=1050)
    tracker.tracks = [track]
    reply = planner.predict(Shot(1, 1_010_000_000, 1_010_000_001, frame))
    assert reply["plan"][0]["hit_in_ms"] == 40
    planner.predict(Shot(2, 1_090_000_000, 1_090_000_001, frame))
    assert track.done


def tracker_note(hit_ms):
    from osu_vision.perception.tracker import Track

    return Track(80, 90, hit_ms=hit_ms, error_ms=2.0)
