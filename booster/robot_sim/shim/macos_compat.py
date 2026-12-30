"""What the K1's Linux allows and macOS does not, patched for the rehearsal only.

- POSIX shared-memory names: macOS allows 31 characters, Linux 255. booster_deploy's
  SyncedArray names (e.g. "/metric_low_state_handler_<pid>_shm") exceed 31, so on macOS a
  long name is replaced by a short hash of it. The same name always gives the same hash, so
  a forked process opening it by name finds the same block.
"""

from __future__ import annotations

import hashlib
import sys
from multiprocessing import shared_memory

MAX_NAME = 30


def patch() -> None:
    if sys.platform != "darwin" or getattr(shared_memory.SharedMemory, "_robot_sim_patched", False):
        return
    original = shared_memory.SharedMemory.__init__

    def __init__(self, name=None, create=False, size=0, *args, **kwargs):
        if name is not None and len(name.lstrip("/")) > MAX_NAME:
            name = "bd_" + hashlib.sha1(name.encode()).hexdigest()[:20]
        original(self, name, create, size, *args, **kwargs)

    shared_memory.SharedMemory.__init__ = __init__
    shared_memory.SharedMemory._robot_sim_patched = True
