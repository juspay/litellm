import os
import shutil
import stat
from pathlib import PurePath
from typing import Final

from litellm._logging import verbose_logger
from litellm.types.mcp import MCPTransport

MCP_STDIO_ENABLED_ENV_VAR: Final = "LITELLM_ENABLE_MCP_STDIO"
MCP_STDIO_DISABLED_MESSAGE: Final = (
    f"stdio MCP servers are disabled on this proxy. "
    f"Set {MCP_STDIO_ENABLED_ENV_VAR}=true on the proxy and restart to enable them"
)


def is_mcp_stdio_enabled() -> bool:
    return os.getenv(MCP_STDIO_ENABLED_ENV_VAR, "").strip().lower() == "true"


def is_mcp_stdio_flag_key(env_var_name: str) -> bool:
    return env_var_name.upper() == MCP_STDIO_ENABLED_ENV_VAR


def is_mcp_stdio_blocked(transport: str | None) -> bool:
    return transport == MCPTransport.stdio and not is_mcp_stdio_enabled()


def warn_if_mcp_stdio_blocked(server_name: str | None, transport: str | None) -> None:
    if is_mcp_stdio_blocked(transport):
        verbose_logger.warning("MCP server '%s' will not start: %s", server_name, MCP_STDIO_DISABLED_MESSAGE)


_WINDOWS_EXECUTABLE_SUFFIXES: Final = (".exe", ".cmd", ".bat", ".com")


def allowed_mcp_stdio_command(command: str) -> str | None:
    """The allowlisted command name ``command`` runs, or None when it may not run (fork #280, C9.9).

    Its basename, with a Windows suffix stripped, must be in MCP_STDIO_ALLOWED_COMMANDS, and it must not be a relative
    path ("./python", "bin/node"): one resolves against the proxy's working directory, where a swapped binary would run
    with the proxy's environment. A bare name is found on PATH at spawn time and an absolute path is a pinned binary;
    pin_mcp_stdio_command checks either on the host that spawns it. String-only, so control planes without the binary
    can validate a config.
    """
    from litellm.constants import MCP_STDIO_ALLOWED_COMMANDS  # noqa: PLC0415  # constants imports this package's types

    if not command:
        return None
    base: Final = os.path.basename(command)
    lowercase: Final = base.lower()
    normalized: Final = next(
        (lowercase.removesuffix(suffix) for suffix in _WINDOWS_EXECUTABLE_SUFFIXES if lowercase.endswith(suffix)),
        lowercase,
    )
    if base not in MCP_STDIO_ALLOWED_COMMANDS and normalized not in MCP_STDIO_ALLOWED_COMMANDS:
        return None
    if os.path.sep in command and not os.path.isabs(command):
        return None
    return normalized


def _refuse_unsafe_stdio_binary(command: str, pinned: str, file_stat: os.stat_result) -> None:
    from fastapi import HTTPException  # noqa: PLC0415  # this module also serves import-light config validation

    if not stat.S_ISREG(file_stat.st_mode):
        raise HTTPException(
            status_code=403, detail=f"MCP stdio command '{command}' resolves to '{pinned}' which is not a regular file."
        )
    if file_stat.st_mode & (stat.S_IWOTH | stat.S_IWGRP):
        raise HTTPException(
            status_code=403,
            detail=f"MCP stdio command '{command}' resolves to '{pinned}' which is a group- or world-writable file; "
            "a swapped binary there would execute with the proxy's environment. "
            "Move the binary to a protected location or pin an allowlisted path.",
        )
    if file_stat.st_uid not in (0, os.geteuid()):
        raise HTTPException(
            status_code=403,
            detail=f"MCP stdio command '{command}' resolves to '{pinned}' which is owned by uid {file_stat.st_uid}; "
            "only root or the proxy's own user may own an executable MCP stdio command.",
        )
    for parent in PurePath(pinned).parents:
        if os.stat(parent).st_mode & stat.S_IWOTH:
            raise HTTPException(
                status_code=403,
                detail=f"MCP stdio command '{command}' resolves to '{pinned}' under the world-writable directory "
                f"'{parent}'; move the binary to a protected location or pin an allowlisted path.",
            )


def _symlink_hops(path: str, remaining: int = 40) -> tuple[str, ...]:
    if remaining == 0 or not os.path.islink(path):
        return ()
    target: Final = os.path.abspath(os.path.join(os.path.dirname(path), os.readlink(path)))
    return (path, *_symlink_hops(target, remaining - 1))


def _refuse_swappable_link(command: str, link: str) -> None:
    from fastapi import HTTPException  # noqa: PLC0415  # this module also serves import-light config validation

    if os.lstat(link).st_uid not in (0, os.geteuid()):
        raise HTTPException(
            status_code=403,
            detail=f"MCP stdio command '{command}' passes through the symlink '{link}' owned by another user; "
            "only root or the proxy's own user may own a link to an MCP stdio command.",
        )
    for parent in PurePath(link).parents:
        if os.stat(parent).st_mode & stat.S_IWOTH:
            raise HTTPException(
                status_code=403,
                detail=f"MCP stdio command '{command}' passes through the symlink '{link}' under the world-writable "
                f"directory '{parent}', where it could be swapped; move it to a protected location.",
            )


def pin_mcp_stdio_command(command: str) -> str:
    """The absolute path the proxy spawns for ``command`` (fork #280, C9.9, C10.8).

    Runs on the host that spawns the process, so unlike the config validators it resolves the command on PATH and
    inspects the binary: opened without following a link, it must be a regular file that neither its group nor others
    can write, owned by root or the proxy's user, under no world-writable directory. Every symlink on the way to it
    must be owned by root or the proxy's user and sit under no world-writable directory, so nobody else can swap one
    between this check and the exec. The spawn gets the absolute path found on PATH rather than the link's final
    target, because a virtualenv's python is a link to the base interpreter and only runs inside the virtualenv when
    started through it. PATH is not consulted again at exec time. Raises HTTPException 403 otherwise.
    """
    from fastapi import HTTPException  # noqa: PLC0415  # this module also serves import-light config validation

    from litellm.constants import MCP_STDIO_ALLOWED_COMMANDS  # noqa: PLC0415  # constants imports this package's types

    if allowed_mcp_stdio_command(command) is None:
        raise HTTPException(
            status_code=403,
            detail=f"MCP stdio command '{command}' is not in the allowlist ({sorted(MCP_STDIO_ALLOWED_COMMANDS)}). "
            "Add it to LITELLM_MCP_STDIO_EXTRA_COMMANDS to allow this command.",
        )
    resolved: Final = shutil.which(command) or (command if os.path.isabs(command) and os.path.isfile(command) else None)
    if resolved is None:
        raise HTTPException(
            status_code=403, detail=f"MCP stdio command '{command}' could not be resolved on this host."
        )
    pinned: Final = os.path.realpath(resolved)
    try:
        descriptor: Final = os.open(pinned, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError as error:
        raise HTTPException(
            status_code=403,
            detail=f"MCP stdio command '{command}' resolves to '{pinned}' which could not be opened for validation: "
            f"{error.strerror}.",
        ) from None
    try:
        _refuse_unsafe_stdio_binary(command, pinned, os.fstat(descriptor))
    finally:
        os.close(descriptor)
    spawned: Final = os.path.abspath(resolved)
    for link in _symlink_hops(spawned):
        _refuse_swappable_link(command, link)
    return spawned
