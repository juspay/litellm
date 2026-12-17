"""Extra context on stderr when the proxy dies to a fatal signal (port of the fork's #124 diagnostics).

With LITELLM_CRASH_DIAGNOSTICS=1 two things are switched on.

faulthandler is enabled for every thread. It runs at the C level, so even a crash inside a C extension
prints the Python stack of each thread, not only the one that received the signal.

A Python handler for the same signals writes the signal, every thread's stack, the asyncio tasks that
are waiting and the last recent-activity marks, then restores the default action and re-raises the
signal, so the process dies exactly as it would have. Python handlers only run once the interpreter
regains control, so this part covers a signal sent to the process (for example SIGABRT from a
supervisor or a watchdog), not an abort raised inside C code, which only faulthandler can report.

Nothing changes when the flag is off.
"""

import asyncio
import faulthandler
import os
import signal
import sys
import threading
import traceback
from collections.abc import Iterable, Mapping
from itertools import islice
from types import FrameType
from typing import Final

from litellm import _crash_marks

ENV_FLAG: Final = "LITELLM_CRASH_DIAGNOSTICS"
FATAL_SIGNALS: Final = (signal.SIGABRT, signal.SIGSEGV, signal.SIGFPE, signal.SIGBUS, signal.SIGILL)
_FRAMES_PER_THREAD: Final = 8
_TASKS_SHOWN: Final = 40


def enabled(environ: Mapping[str, str] = os.environ) -> bool:
    return environ.get(ENV_FLAG, "").strip().lower() in ("1", "true", "yes")


def _stack(frame: FrameType | None) -> tuple[str, ...]:
    if frame is None:
        return ()
    walked: Final = islice(traceback.walk_stack(frame), _FRAMES_PER_THREAD)
    return tuple(f"      {step.f_code.co_filename}:{line} in {step.f_code.co_name}" for step, line in walked)


def _thread_lines(faulting: threading.Thread, frames: Mapping[int, FrameType]) -> tuple[str, ...]:
    def describe(thread: threading.Thread) -> tuple[str, ...]:
        flag: Final = " <= received the signal" if thread is faulting else ""
        header: Final = f"  name={thread.name!r} ident={thread.ident} native_id={thread.native_id}{flag}"
        return (header, *_stack(frames.get(thread.ident or -1)))

    return tuple(
        line for thread in threading.enumerate() for line in describe(thread)
    )  # comprehension-ok: flattens one header plus stack per thread


def _task_lines(tasks: Iterable["asyncio.Task[object]"]) -> tuple[str, ...]:
    def describe(index: int, task: "asyncio.Task[object]") -> str:
        coro: Final = task.get_coro()
        frame: Final = getattr(coro, "cr_frame", None)
        where: Final = (
            f" waiting at {frame.f_code.co_filename}:{frame.f_lineno} in {frame.f_code.co_name}"
            if isinstance(frame, FrameType)
            else ""
        )
        return f"  task[{index}]: {coro!r}{where}"

    shown: Final = list(tasks)[:_TASKS_SHOWN]
    return (f"  {len(shown)} task(s) shown", *(describe(index, task) for index, task in enumerate(shown)))


def _signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except ValueError:
        return "unknown"


def report(
    signum: int,
    faulting: threading.Thread,
    frames: Mapping[int, FrameType],
    tasks: Iterable["asyncio.Task[object]"],
    marks: tuple[tuple[float, str], ...],
) -> str:
    """The text written to stderr for a fatal signal."""
    name: Final = _signal_name(signum)
    recent: Final = tuple(f"  +{at:.3f}s {event}" for at, event in marks) or ("  (none)",)
    return "\n".join(
        (
            f"\n==== LITELLM CRASH DIAGNOSTICS (pid={os.getpid()}, signal={signum} {name}) ====",
            "-- threads --",
            *_thread_lines(faulting, frames),
            "-- asyncio tasks --",
            *_task_lines(tasks),
            "-- recent activity (oldest first) --",
            *recent,
            "==== END CRASH DIAGNOSTICS (the faulthandler trace follows) ====\n",
        )
    )


def _running_tasks() -> tuple["asyncio.Task[object]", ...]:
    try:
        return tuple(asyncio.all_tasks(asyncio.get_running_loop()))
    except RuntimeError:
        return ()


def _on_fatal_signal(signum: int, frame: FrameType | None) -> None:
    try:
        text: Final = report(
            signum,
            threading.current_thread(),
            sys._current_frames(),  # pyright: ignore[reportPrivateUsage]  # the stdlib's one way to read every thread's stack
            _running_tasks(),
            _crash_marks.snapshot(),
        )
        _ = os.write(2, text.encode("utf-8", "replace"))
    except Exception:  # noqa: BLE001, S110  # the process is dying, so no failure here may stop the signal below
        pass
    _ = signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def install(environ: Mapping[str, str] = os.environ) -> bool:
    """Install the handlers when LITELLM_CRASH_DIAGNOSTICS is on. Returns whether it did."""
    if not enabled(environ):
        return False
    _crash_marks.enable()
    for fatal in FATAL_SIGNALS:
        _ = signal.signal(fatal, _on_fatal_signal)
    faulthandler.enable(file=sys.stderr, all_threads=True)
    return True
