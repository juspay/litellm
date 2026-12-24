"""The proxy spawns a stdio MCP server only from an allowlisted command it has pinned to a binary nobody else can swap
(fork #280, C9.9, C10.8)."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy.mcp_server.stdio_gate import allowed_mcp_stdio_command, pin_mcp_stdio_command


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        pytest.param("python3", "python3", id="bare-name"),
        pytest.param("/usr/bin/python3", "python3", id="absolute-path"),
        pytest.param("NPX.cmd", "npx", id="windows-suffix"),
        pytest.param("./python3", None, id="relative-to-the-working-directory"),
        pytest.param("bin/node", None, id="relative-subdirectory"),
        pytest.param("bash", None, id="not-allowlisted"),
        pytest.param("", None, id="empty"),
    ],
)
def test_only_an_allowlisted_bare_name_or_absolute_path_may_run(command: str, expected: str | None) -> None:
    assert allowed_mcp_stdio_command(command) == expected


def _binary(directory: Path, mode: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    binary: Final = directory / "python3"
    binary.write_bytes(b"#!/bin/sh\n")
    binary.chmod(mode)
    return binary


def test_a_command_found_through_a_symlink_on_path_spawns_the_absolute_path_found_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The returned path is what gets exec'd; the link it names was checked, so nobody else can swap it."""
    (tmp_path / "python3").symlink_to(os.path.realpath(sys.executable))
    monkeypatch.setenv("PATH", str(tmp_path))

    assert pin_mcp_stdio_command("python3") == str(tmp_path / "python3")


def test_a_virtualenv_python_is_spawned_inside_its_virtualenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """A virtualenv's python links to the base interpreter, which runs outside the virtualenv when started directly."""
    monkeypatch.setenv("PATH", os.path.dirname(sys.executable))
    spawned: Final = pin_mcp_stdio_command("python3")

    prefix: Final = subprocess.run(
        (spawned, "-c", "import sys; print(sys.prefix)"), capture_output=True, text=True, check=True, timeout=60
    ).stdout.strip()

    assert prefix == sys.prefix


def test_a_link_under_a_world_writable_directory_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared: Final = tmp_path / "shared"
    shared.mkdir()
    (shared / "python3").symlink_to(os.path.realpath(sys.executable))
    shared.chmod(0o777)
    monkeypatch.setenv("PATH", str(shared))

    with pytest.raises(HTTPException) as refused:
        pin_mcp_stdio_command("python3")

    assert refused.value.status_code == 403
    assert f"symlink '{shared / 'python3'}' under the world-writable directory" in str(refused.value.detail)


@pytest.mark.parametrize(
    ("mode", "refusal"),
    [
        pytest.param(0o775, "group- or world-writable file", id="group-writable"),
        pytest.param(0o757, "group- or world-writable file", id="world-writable"),
    ],
)
def test_a_binary_others_can_write_is_refused(tmp_path: Path, mode: int, refusal: str) -> None:
    binary: Final = _binary(tmp_path / "bin", mode)

    with pytest.raises(HTTPException) as refused:
        pin_mcp_stdio_command(str(binary))

    assert refused.value.status_code == 403
    assert refusal in str(refused.value.detail)


def test_a_binary_under_a_world_writable_directory_is_refused(tmp_path: Path) -> None:
    shared: Final = tmp_path / "shared"
    binary: Final = _binary(shared, 0o755)
    shared.chmod(0o777)

    with pytest.raises(HTTPException) as refused:
        pin_mcp_stdio_command(str(binary))

    assert refused.value.status_code == 403
    assert f"under the world-writable directory '{os.path.realpath(shared)}'" in str(refused.value.detail)


@pytest.mark.parametrize("command", ["./python3", "bash", "/definitely/not/here/python3"])
def test_a_command_that_is_not_allowlisted_or_not_on_this_host_is_refused(command: str) -> None:
    with pytest.raises(HTTPException) as refused:
        pin_mcp_stdio_command(command)

    assert refused.value.status_code == 403


def test_the_spawn_hands_over_the_pinned_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PATH is consulted once, at the check: the stdio config carries the absolute path, not the bare name."""
    from litellm.proxy._types import MCPTransport
    from litellm.proxy.mcp_server import upstream
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    (tmp_path / "python3").symlink_to(os.path.realpath(sys.executable))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")
    monkeypatch.setattr(upstream, "pin_mcp_stdio_command", pin_mcp_stdio_command)
    server: Final = MCPServer(
        server_id="stdio", name="stdio", transport=MCPTransport.stdio, command="python3", args=["server.py"]
    )

    config: Final = upstream._stdio_config(server, None)  # pyright: ignore[reportPrivateUsage]

    assert config is not None
    assert config.get("command") == str(tmp_path / "python3")
