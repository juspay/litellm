import os
import signal
import subprocess
import sys
from typing import Final

import pytest

from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")

_PROGRAM: Final = """
import os
import signal
import threading

from litellm import _crash_marks
from litellm.proxy import crash_diagnostics

assert crash_diagnostics.install()
threading.Thread(target=threading.Event().wait, name="idle-worker", daemon=True).start()
_crash_marks.mark("about to crash")
{crash}
"""


def _crash(crash: str) -> subprocess.CompletedProcess[str]:
    return run_child_interpreter(
        _PROGRAM.format(crash=crash), env={**os.environ, "LITELLM_CRASH_DIAGNOSTICS": "1"}, timeout=60
    )


def test_a_native_abort_still_dumps_every_threads_stack_and_dies_by_that_signal() -> None:
    crashed: Final = _crash("os.abort()")

    assert crashed.returncode == -signal.SIGABRT
    assert "Fatal Python error: Aborted" in crashed.stderr
    assert crashed.stderr.count("Thread 0x") >= 2


def test_a_signal_sent_to_the_process_prints_the_full_report_and_still_dies_by_it() -> None:
    crashed: Final = _crash("os.kill(os.getpid(), signal.SIGABRT)")

    assert crashed.returncode == -signal.SIGABRT
    assert "LITELLM CRASH DIAGNOSTICS" in crashed.stderr
    assert "SIGABRT" in crashed.stderr
    assert "name='idle-worker'" in crashed.stderr
    assert "about to crash" in crashed.stderr
