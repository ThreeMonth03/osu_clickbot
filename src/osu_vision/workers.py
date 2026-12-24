"""Worker processes that never outlive the program that started them."""

import os
import threading
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, parent_process


def _follow_parent() -> None:
    """Leave the terminal's group, and end when the main program is gone.

    Ctrl+C then reaches the main program only, which can save and finish. A
    killed program cannot clean up, so each worker watches for that itself.
    """
    os.setsid()
    parent = parent_process()

    def watch() -> None:
        if parent is not None:
            parent.join()
            os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def worker_pool(workers: int) -> ProcessPoolExecutor:
    """Processes started afresh, so they inherit no CUDA state."""
    return ProcessPoolExecutor(
        workers, mp_context=get_context("spawn"), initializer=_follow_parent
    )
