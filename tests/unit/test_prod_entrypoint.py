"""The shell-free production entrypoint, exercised in real child processes.

Each test starts a fresh interpreter with a chosen RLIMIT_CORE, runs the shim against a stand-in dispatcher and reads
back what the exec'd program actually inherited: its core limits, its argv and its process id.
"""

import os
import re
import resource
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DOCKER_DIR: Final = REPO_ROOT / "litellm" / "deploy" / "docker"
SHIM: Final = DOCKER_DIR / "prod_entrypoint.py"
SIX_GIB: Final = 6 * 1024**3
ONE_MIB: Final = 1024**2

_DISPATCHER_SOURCE: Final = """#!{python}
import json, os, resource, sys
soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
print(json.dumps({{"argv": sys.argv, "pid": os.getpid(), "soft": soft, "hard": hard}}))
"""


class _DispatcherReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    argv: tuple[str, ...]
    pid: int
    soft: int
    hard: int


_DRIVER: Final = """
import os, sys
sys.path.insert(0, sys.argv[1])
import prod_entrypoint
print(os.getpid(), flush=True)
prod_entrypoint.main(sys.argv[3:], dispatcher=sys.argv[2])
"""


def _starting_core_limits(soft: int, hard: int) -> Callable[[], None]:
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CORE, (soft, hard))

    return apply


def _run_shim(tmp_path: Path, soft: int, hard: int, args: tuple[str, ...]) -> tuple[int, _DispatcherReport, str]:
    dispatcher = tmp_path / "docker-entrypoint.sh"
    dispatcher.write_text(_DISPATCHER_SOURCE.format(python=sys.executable))
    dispatcher.chmod(0o755)
    result = subprocess.run(
        (sys.executable, "-I", "-c", _DRIVER, str(DOCKER_DIR), str(dispatcher), *args),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
        preexec_fn=_starting_core_limits(soft, hard),
    )
    shim_pid, report = result.stdout.splitlines()
    return int(shim_pid), _DispatcherReport.model_validate_json(report), result.stderr


def _hard_limit_is_unlimited() -> bool:
    return resource.getrlimit(resource.RLIMIT_CORE)[1] == resource.RLIM_INFINITY


@pytest.mark.skipif(not _hard_limit_is_unlimited(), reason="needs a process allowed an unlimited core hard limit")
def test_a_zero_soft_limit_is_raised_to_six_gib_with_the_hard_limit_capped_to_match(tmp_path: Path) -> None:
    _, report, stderr = _run_shim(tmp_path, 0, resource.RLIM_INFINITY, ("--port", "4000"))

    assert (report.soft, report.hard) == (SIX_GIB, SIX_GIB)
    assert stderr == ""


def test_a_hard_limit_that_cannot_be_raised_still_lifts_the_soft_limit_up_to_it(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root may raise the hard limit, so the fallback never runs")

    _, report, stderr = _run_shim(tmp_path, 0, ONE_MIB, ())

    assert (report.soft, report.hard) == (ONE_MIB, ONE_MIB)
    assert re.fullmatch(rf"prod_entrypoint: RLIMIT_CORE hard={ONE_MIB}, could not raise it to {SIX_GIB}\n", stderr)


def test_a_zero_hard_limit_reports_the_failure_and_still_starts_the_server(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root may raise the hard limit, so the fallback never runs")

    _, report, stderr = _run_shim(tmp_path, 0, 0, ("proxy",))

    assert (report.soft, report.hard) == (0, 0)
    assert report.argv[1:] == ("proxy",)
    assert stderr.startswith("prod_entrypoint: RLIMIT_CORE hard=0, could not raise it to")


def test_the_dispatcher_replaces_the_shim_in_the_same_process_with_every_argument_unchanged(tmp_path: Path) -> None:
    args = ("--port", "4000", "--config", "/etc/litellm/config with spaces.yaml", "")

    shim_pid, report, _ = _run_shim(tmp_path, 0, ONE_MIB, args)

    assert report.pid == shim_pid
    assert report.argv == (str(tmp_path / "docker-entrypoint.sh"), *args)


def test_the_shim_hands_over_to_the_image_dispatcher_by_default() -> None:
    source = SHIM.read_text()

    assert 'IMAGE_DISPATCHER: Final = "/app/docker-entrypoint.sh"' in source
    assert re.search(r"^if __name__ == \"__main__\":\n    main\(sys\.argv\[1:\]\)\n\Z", source, re.MULTILINE)


@pytest.mark.parametrize("dockerfile", ("Dockerfile", "Dockerfile.fips"))
def test_each_image_ships_the_shim_where_the_production_command_override_runs_it(dockerfile: str) -> None:
    text = (DOCKER_DIR / dockerfile).read_text()
    ignore = (DOCKER_DIR / f"{dockerfile}.dockerignore").read_text().splitlines()

    assert "COPY litellm/deploy/docker/prod_entrypoint.py /app/docker/prod_entrypoint.py" in text.splitlines()
    assert "!litellm/deploy/docker/prod_entrypoint.py" in ignore
    assert text.index("/app/docker/prod_entrypoint.py") < text.index("chown -R 65532:0 /app ")
    assert 'ENTRYPOINT ["/app/docker-entrypoint.sh"]' in text
