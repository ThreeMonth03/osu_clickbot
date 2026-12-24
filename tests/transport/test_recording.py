import json

import numpy as np
import pytest

from osu_vision.transport.protocol import Shot
from osu_vision.transport.recording import Recorder


def test_chunking_partial_flush_and_no_overwrite(tmp_path):
    folder = tmp_path / "capture"
    recorder = Recorder(folder, {"context": "test"}, chunk_size=2)
    for seq in range(3):
        recorder.add(
            Shot(seq, 100 + seq, 110 + seq, np.full((2, 2, 3), seq, "u1")),
            {"seq": seq, "action_applied": False},
        )
    assert recorder.close() == {"saved": 3, "dropped": 0, "error": None}
    chunks = sorted(folder.glob("*.npz"))
    assert len(chunks) == 2
    with np.load(chunks[-1]) as data:
        assert data["metadata"].tolist() == [[2, 102, 112]]
    assert (
        json.loads((folder / "session.json").read_text())["labels"] == "none"
    )
    with pytest.raises(FileExistsError):
        Recorder(folder, {})
