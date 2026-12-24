"""Bounded background recording. Disk writes never block the replies."""

import json
from pathlib import Path
from queue import Full, Queue
from threading import Thread

import numpy as np

from osu_vision.transport.protocol import Shot


class Recorder:
    def __init__(
        self, directory: str | Path, metadata: dict, chunk_size: int = 128
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.metadata = {
            "action_applied": False,
            **metadata,
            "kind": "captured_lazer_pixels",
            "labels": "none",
        }
        (self.directory / "session.json").write_text(
            json.dumps(self.metadata, indent=2)
        )
        self.queue = Queue(maxsize=512)
        self.chunk_size = chunk_size
        self.dropped = 0
        self.saved = 0
        self.error: str | None = None
        self.worker = Thread(target=self._run, daemon=True)
        self.worker.start()

    def add(self, shot: Shot, prediction: dict):
        try:
            self.queue.put_nowait((shot, prediction))
        except Full:
            self.dropped += 1

    def _run(self):
        batch = []
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    if batch:
                        self._save(batch)
                    return
                batch.append(item)
                if len(batch) == self.chunk_size:
                    self._save(batch)
                    batch = []
        except Exception as error:  # noqa: BLE001 - the session reports it
            self.error = str(error) or type(error).__name__

    def _save(self, batch: list[tuple[Shot, dict]]):
        shots = [shot for shot, _ in batch]
        stamps = [(s.seq, s.captured_ns, s.sent_ns) for s in shots]
        # Uncompressed NPZ saves CPU; chunks keep the memory bounded.
        np.savez(
            self.directory / f"frames_{shots[0].seq:07}.npz",
            frames=np.stack([shot.frame for shot in shots]),
            metadata=np.array(stamps, dtype=np.int64),
            sounds=np.concatenate([shot.sounds for shot in shots]),
        )
        with (self.directory / "predictions.jsonl").open("a") as out:
            for shot, prediction in batch:
                line = {"capture_qpc_ns": shot.captured_ns, **prediction}
                out.write(json.dumps(line) + "\n")
        self.saved += len(batch)

    def close(self):
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=0.1)
                break
            except Full:
                continue
        self.worker.join(timeout=30)
        if self.worker.is_alive():
            self.error = "Recorder did not finish within 30 seconds"
        result = {
            "saved": self.saved,
            "dropped": self.dropped,
            "error": self.error,
        }
        (self.directory / "session.json").write_text(
            json.dumps({**self.metadata, "recording": result}, indent=2)
        )
        return result
