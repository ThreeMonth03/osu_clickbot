"""Keep the performer going, and stop it for any reason to stop."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from typing import Protocol

from osu_vision.play.performer import Performer
from osu_vision.play.script import read_schedule
from osu_vision.stats import percentiles
from osu_vision.transport.protocol import Shot

TICK_S = 0.001
# Python would otherwise let another thread run for 5 ms at a time.
SWITCH_S = 0.0005


class Watched(Protocol):
    def problem(self) -> str | None: ...


class Asker(Protocol):
    def ask(self, shot: Shot) -> dict: ...


class Guard:
    """The first reason to stop, remembered for everybody who asks."""

    def __init__(self, target: Watched, stop_wanted: Callable[[], bool]):
        self._target, self._stop_wanted = target, stop_wanted
        self._reason: str | None = None

    def problem(self) -> str | None:
        if self._reason is None:
            stopped = "stop_key" if self._stop_wanted() else None
            self._reason = stopped or self._target.problem()
        return self._reason


class Stagehand:
    """Runs the performer on its own thread, by the clock of the frames."""

    def __init__(self, performer: Performer, guard: Guard):
        self.error: str | None = None
        self._performer, self._guard = performer, guard
        self._quitting = threading.Event()
        self._worker = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> Stagehand:
        self._usual_s = sys.getswitchinterval()
        sys.setswitchinterval(SWITCH_S)
        self._worker.start()
        return self

    def __exit__(self, *_) -> None:
        self._quitting.set()
        self._worker.join(timeout=2)
        sys.setswitchinterval(self._usual_s)

    def _run(self) -> None:
        try:
            while not self._quitting.is_set() and not self._guard.problem():
                self._performer.act(time.perf_counter_ns() / 1e6)
                time.sleep(TICK_S)
        except Exception as error:  # noqa: BLE001 - reported with the run
            self.error = str(error) or type(error).__name__
        finally:
            self._performer.release()

    def report(self) -> dict:
        late = self._performer.late_ms
        return {
            "presses": len(late),
            "press_late_ms": percentiles(late),
            "input_error": self.error,
        }


class Prompter:
    """Ask the receiver, and hand its schedule to the performer."""

    def __init__(self, asker: Asker, performer: Performer):
        self._asker, self._performer = asker, performer

    def ask(self, shot: Shot) -> dict:
        reply = self._asker.ask(shot)
        self._performer.take(read_schedule(reply))
        return {"seq": reply["seq"], "from_ms": reply["from_ms"]}
