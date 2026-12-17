import asyncio
import signal
import sys
import threading
from typing import Final

import pytest

from litellm.proxy import crash_diagnostics


def _stuck_in_a_known_function(started: threading.Event, release: threading.Event) -> None:
    started.set()
    _ = release.wait(5)


def test_the_report_names_the_signal_the_threads_their_stacks_and_the_recent_marks() -> None:
    started: Final = threading.Event()
    release: Final = threading.Event()
    worker: Final = threading.Thread(target=_stuck_in_a_known_function, args=(started, release), name="busy-worker")
    worker.start()
    _ = started.wait(5)
    try:
        text: Final = crash_diagnostics.report(
            signal.SIGABRT,
            threading.current_thread(),
            sys._current_frames(),  # pyright: ignore[reportPrivateUsage]  # the stdlib's one way to read every thread's stack
            (),
            ((1.5, "observed_load_sync backends=2"),),
        )
    finally:
        release.set()
        worker.join()

    assert "signal=6 SIGABRT" in text
    assert f"name={threading.current_thread().name!r}" in text
    assert "<= received the signal" in text
    assert "name='busy-worker'" in text
    assert "in _stuck_in_a_known_function" in text
    assert "+1.500s observed_load_sync backends=2" in text


def test_an_unknown_signal_number_still_reports() -> None:
    text: Final = crash_diagnostics.report(999, threading.current_thread(), {}, (), ())

    assert "signal=999 unknown" in text
    assert "(none)" in text


@pytest.mark.asyncio
async def test_the_report_shows_where_each_task_is_waiting() -> None:
    gate: Final = asyncio.Event()

    async def waiting_on_the_gate() -> None:
        _ = await gate.wait()

    task: Final = asyncio.create_task(waiting_on_the_gate())
    await asyncio.sleep(0)
    try:
        text: Final = crash_diagnostics.report(signal.SIGSEGV, threading.current_thread(), {}, (task,), ())
    finally:
        gate.set()
        await task

    assert "1 task(s) shown" in text
    assert "waiting_on_the_gate" in text
    assert "waiting at" in text


@pytest.mark.parametrize(("value", "on"), [("1", True), ("true", True), ("YES", True), ("0", False), ("", False)])
def test_the_flag_reads_the_usual_truthy_values(value: str, on: bool) -> None:
    assert crash_diagnostics.enabled({crash_diagnostics.ENV_FLAG: value}) is on


def test_install_leaves_the_signal_handlers_alone_when_the_flag_is_off() -> None:
    before: Final = signal.getsignal(signal.SIGABRT)

    assert crash_diagnostics.install({}) is False
    assert signal.getsignal(signal.SIGABRT) is before
