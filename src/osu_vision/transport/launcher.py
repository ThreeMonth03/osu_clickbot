"""Start the receiver as a child process and wait until it listens."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

from osu_vision.paths import ROOT
from osu_vision.transport.wsl import NO_WINDOW

ENTRY = "scripts/osu_lab.py"


def wsl_command(distro: str, linux_root: str) -> list[str]:
    return [
        "wsl.exe",
        "-d",
        distro,
        "--cd",
        linux_root,
        "--exec",
        ".venv/bin/python",
        ENTRY,
    ]


def windows_command() -> list[str]:
    return [sys.executable, str(ROOT / ENTRY)]


class ReceiverProcess:
    """A receiver whose output is copied to one log file."""

    def __init__(self, command: list[str], log: Path):
        self.log = log
        self._command = command
        self._ready: Queue[bool] = Queue()

    def __enter__(self) -> ReceiverProcess:
        self._process = subprocess.Popen(
            self._command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            creationflags=NO_WINDOW,
        )
        self._reader = Thread(target=self._copy_log, daemon=True)
        self._reader.start()
        return self

    def __exit__(self, *_) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            self._process.wait(timeout=10)
        self._reader.join(timeout=2)

    def _copy_log(self):
        output = self._process.stdout
        if output is None:
            return
        with output, self.log.open("w", encoding="utf-8") as target:
            for line in output:
                target.write(line)
                target.flush()
                if line.strip() == "READY":
                    self._ready.put(True)

    def wait_ready(self, seconds: float = 60) -> None:
        deadline = time.monotonic() + seconds
        while self._process.poll() is None and time.monotonic() < deadline:
            try:
                self._ready.get(timeout=0.2)
            except Empty:
                continue
            return
        raise RuntimeError(f"Receiver did not become ready; see {self.log}")

    def finish(self, seconds: float = 60) -> bool:
        """Wait for a normal exit; return whether the receiver succeeded."""
        try:
            return self._process.wait(timeout=seconds) == 0
        except subprocess.TimeoutExpired:
            return False
