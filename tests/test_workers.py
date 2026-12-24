"""Workers must not stay behind when the main program is killed."""

import os
import subprocess
import sys
import time
from pathlib import Path

PROGRAM = """
import os, signal
from osu_vision.workers import worker_pool

if __name__ == "__main__":
    with worker_pool(1) as pool:
        print(pool.submit(os.getpid).result(), flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
"""


def running(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1]
    except FileNotFoundError:
        return False
    return state.split()[0] != "Z"


def test_workers_end_with_a_killed_program(tmp_path):
    program = tmp_path / "program.py"
    program.write_text(PROGRAM)
    source = Path(__file__).parents[1] / "src"
    result = subprocess.run(
        [sys.executable, program],
        env={**os.environ, "PYTHONPATH": str(source)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    worker = int(result.stdout)
    for _ in range(100):
        if not running(worker):
            return
        time.sleep(0.05)
    os.kill(worker, 9)
    raise AssertionError("The worker outlived its program")
