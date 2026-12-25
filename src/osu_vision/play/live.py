"""Join eyes, brain and hands into one session. Windows only."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from osu_vision.capture.session import Ears, Session
from osu_vision.capture.target import Target
from osu_vision.play.brain import Brain
from osu_vision.play.keys import ESCAPE, WindowsHands, is_down
from osu_vision.play.performer import Performer, Stage
from osu_vision.play.script import read_schedule
from osu_vision.play.stagehand import Guard, Stagehand
from osu_vision.transport.client import RemotePolicy
from osu_vision.transport.protocol import Shot


class Prompter:
    """Ask the brain in WSL, and hand its schedule to the performer."""

    def __init__(self, policy: RemotePolicy, performer: Performer):
        self._policy, self._performer = policy, performer

    def ask(self, shot: Shot) -> dict:
        reply = self._policy.ask(shot)
        self._performer.take(read_schedule(reply))
        return {"seq": reply["seq"], "from_ms": reply["from_ms"]}


class Soloist:
    """The same with a brain in this very process."""

    def __init__(self, brain: Brain, performer: Performer):
        self._brain, self._performer = brain, performer

    def ask(self, shot: Shot) -> dict:
        schedule = self._brain.think(shot)
        self._performer.take(schedule)
        return {"seq": shot.seq, "from_ms": schedule.from_ms}


@contextmanager
def on_stage(
    target: Target,
    thinker: RemotePolicy | Brain,
    ears: Ears | None = None,
    stop_keys: tuple[int, ...] = (ESCAPE,),
) -> Iterator[Session]:
    """Yield a session whose answers are carried out, until it ends.

    Escape also pauses the game, so it always belongs to the stop keys.
    """
    guard = Guard(target, lambda: any(map(is_down, stop_keys)))
    performer = Performer(WindowsHands(Stage(target.region)))
    asker = (
        Soloist(thinker, performer)
        if isinstance(thinker, Brain)
        else Prompter(thinker, performer)
    )
    with Stagehand(performer, guard) as stagehand:
        session = Session(guard, asker, ears)
        yield session
    session.result.played = stagehand.report()
