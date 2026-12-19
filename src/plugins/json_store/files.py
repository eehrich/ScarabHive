"""File writes that survive a reader holding the file open on Windows, and a file's signature."""

from __future__ import annotations

import logging
import os
import time
from typing import Tuple

logger = logging.getLogger(__name__)


# Windows refuses os.replace onto a file another process has open, and a read
# that lands during a replace -- both with PermissionError. Retry briefly.
# Elsewhere a PermissionError is a real permission problem: raise at once.
_RETRY_SHARING = os.name == "nt"


_SHARING_ATTEMPTS = 40


_SHARING_PAUSE_S = 0.05


def _retry_sharing_violation(fn):
    for attempt in range(_SHARING_ATTEMPTS):
        try:
            return fn()
        except PermissionError:
            if not _RETRY_SHARING or attempt == _SHARING_ATTEMPTS - 1:
                raise
            time.sleep(_SHARING_PAUSE_S)


def _file_sig(st: os.stat_result) -> Tuple[int, int, int]:
    """Identity, time and size: a file another process put in place differs
    in its inode even when time and size happen to match."""
    return (st.st_ino, st.st_mtime_ns, st.st_size)
