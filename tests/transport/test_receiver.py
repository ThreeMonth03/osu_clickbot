import socket

import numpy as np
import pytest

from osu_vision.transport.client import connect
from osu_vision.transport.launcher import ReceiverProcess, windows_command
from osu_vision.transport.protocol import SOUND, Shot, check_reply
from osu_vision.transport.receiver import FrameOrder


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_receiver_process_answers_records_and_exits(tmp_path):
    port, recorded = free_port(), tmp_path / "frames"
    command = [
        *windows_command(),
        "receive",
        *("--port", str(port)),
        *("--output", str(tmp_path / "report.json")),
        *("--record", str(recorded)),
    ]
    frame = np.full((192, 256, 3), 7, np.uint8)
    with ReceiverProcess(command, tmp_path / "log.txt") as receiver:
        receiver.wait_ready(30)
        with connect("127.0.0.1", port) as policy:
            for seq in range(3):
                sounds = np.array([(90 + seq, 0.25)], SOUND)
                shot = Shot(seq, 100 + seq, 200 + seq, frame, sounds)
                reply = policy.ask(shot)
                assert reply == {"seq": seq, "action_applied": False}
        assert receiver.finish(20)
    with np.load(recorded / "frames_0000000.npz") as data:
        assert (data["frames"] == 7).all()
        assert data["sounds"]["at_ns"].tolist() == [90, 91, 92]
        assert data["metadata"].tolist() == [
            [seq, 100 + seq, 200 + seq] for seq in range(3)
        ]


@pytest.mark.parametrize("stamps", [(0, 20, 30), (1, 10, 30), (1, 20, 19)])
def test_frame_order_rejects_repeats_and_time_travel(stamps):
    order, blank = FrameOrder(), np.zeros((2, 2, 3), np.uint8)
    order.check(Shot(0, 10, 11, blank))
    with pytest.raises(ValueError):
        order.check(Shot(*stamps, blank))


@pytest.mark.parametrize(
    "reply", [{"seq": 2, "action_applied": False}, {"seq": 1}]
)
def test_reply_must_match_and_must_not_have_acted(reply):
    with pytest.raises(RuntimeError):
        check_reply(reply, 1)
