"""Recent-activity marks for crash diagnostics.

Stdlib only, so any layer can call ``mark`` without an import cycle. It does nothing until
``litellm.proxy.crash_diagnostics`` enables it with LITELLM_CRASH_DIAGNOSTICS=1.
"""

import threading
import time
from collections import deque
from typing import Final

_MAX_MARKS: Final = 50


class RecentMarks:
    """The last few marks, kept only once enabled."""

    def __init__(self, limit: int = _MAX_MARKS) -> None:
        self._limit: Final = limit
        self._lock: Final = threading.Lock()
        self._recent: deque[tuple[float, str]] | None = None  # mutable-ok: a bounded ring buffer read on a crash

    def enable(self) -> None:
        with self._lock:
            if self._recent is None:
                self._recent = deque(maxlen=self._limit)

    def mark(self, event: str) -> None:
        if self._recent is None:
            return
        with self._lock:
            self._recent.append((time.monotonic(), event))

    def snapshot(self) -> tuple[tuple[float, str], ...]:
        with self._lock:
            return () if self._recent is None else tuple(self._recent)


_MARKS: Final = RecentMarks()


def enable() -> None:
    _MARKS.enable()


def mark(event: str) -> None:
    """Note what the process is doing, for the crash dump. A no-op unless diagnostics are on."""
    _MARKS.mark(event)


def snapshot() -> tuple[tuple[float, str], ...]:
    return _MARKS.snapshot()
