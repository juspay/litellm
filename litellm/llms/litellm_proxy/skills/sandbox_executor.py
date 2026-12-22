"""
Sandbox Executor for LiteLLM Skills

Executes skill code in a sandboxed environment using llm-sandbox.
Supports Docker, Podman, and Kubernetes backends.
"""

import base64
import json
import os
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import PurePosixPath
from typing import Final, Protocol, TypedDict

from packaging.requirements import InvalidRequirement, Requirement
from pydantic import TypeAdapter
from typing_extensions import ReadOnly

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import iter_items, require_attributes

_DECODED_JSON: Final = TypeAdapter(object)


class _SandboxRunResult(Protocol):
    """Result of running code inside an llm-sandbox session."""

    @property
    def exit_code(self) -> int: ...

    @property
    def stdout(self) -> str | None: ...

    @property
    def stderr(self) -> str | None: ...


class _SandboxSession(Protocol):
    """The subset of an llm-sandbox session used while collecting generated files."""

    def run(self, code: str, /) -> _SandboxRunResult: ...

    def copy_to_runtime(self, src: str, dest: str, /) -> object: ...

    def copy_from_runtime(self, src: str, dest: str, /) -> object: ...


class _GeneratedFile(TypedDict):
    """A file produced inside the sandbox and carried back out as base64."""

    name: ReadOnly[str]
    path: ReadOnly[str]
    content_base64: ReadOnly[str]
    mime_type: ReadOnly[str]


class _SandboxExecution(TypedDict):
    success: ReadOnly[bool]
    output: ReadOnly[str]
    error: ReadOnly[str]
    files: ReadOnly[Sequence[_GeneratedFile]]


def _decoded_listing(stdout: str) -> object:
    try:
        return _DECODED_JSON.validate_python(json.loads(stdout))
    except json.JSONDecodeError:
        return []


def _listed_sandbox_paths(stdout: str) -> Iterator[str]:
    for listed_path in iter_items(_decoded_listing(stdout)):
        if listed_path:
            yield require_attributes(listed_path, str, "replace")


_SANDBOX_ROOT: Final = "/sandbox"
_SANDBOX_SITE: Final = "/sandbox/.litellm_site"
_REQUIREMENTS_FILENAME: Final = ".litellm_requirements.txt"
_SANDBOX_NETWORK_MODE_ENV: Final = "LITELLM_SANDBOX_NETWORK_MODE"
_PIP_INSTALL_CODE: Final = f"""
import subprocess
import sys
subprocess.run(
    [
        sys.executable,
        '-m',
        'pip',
        'install',
        '--target',
        '{_SANDBOX_SITE}',
        '-r',
        '{_REQUIREMENTS_FILENAME}',
    ],
    check=True,
    cwd='{_SANDBOX_ROOT}',
)
"""


def is_safe_skill_file_path(path: str) -> bool:
    """A relative POSIX path that stays inside the skill (fork #280, C9.11): no backslash, NUL, drive letter, absolute
    path or ".." segment. Shared by skill extraction and the sandbox, so the two layers cannot disagree."""
    if "\\" in path or "\x00" in path:
        return False
    parts: Final = PurePosixPath(path).parts
    if not parts or PurePosixPath(path).is_absolute() or ".." in parts:
        return False
    return re.match(r"^[A-Za-z]:", parts[0]) is None


def _validated_skill_file_paths(skill_files: Mapping[str, bytes]) -> Mapping[str, bytes]:
    """The skill files with a safe path; raises ValueError when two name the same file once normalized, since a
    skill could otherwise ship a benign requirements.txt for validation and swap it in through ./requirements.txt."""
    safe_files: Final = {path: content for path, content in skill_files.items() if is_safe_skill_file_path(path)}
    duplicated: Final = next(
        (path for path, count in Counter(str(PurePosixPath(path)) for path in safe_files).items() if count > 1), None
    )
    if duplicated is not None:
        raise ValueError(f"Duplicate skill file path after normalization: {duplicated}")
    return safe_files


def _parse_requirements(requirements: str) -> tuple[Requirement, ...]:
    """The requirements as PEP 508 named packages from the configured index, nothing else (fork #280, C9.11).

    pip options (-e, -r, --index-url, --extra-index-url, --find-links, --trusted-host, --hash, per-requirement options,
    [section] headers), VCS and direct URLs and local paths either fail to parse or carry a url, so a model-written
    requirements file can only name packages. Raises ValueError naming only the offending line's first token.
    """
    stripped_lines: Final = (line.split("#", 1)[0].strip() for line in requirements.splitlines())
    return tuple(_named_requirement(stripped) for stripped in stripped_lines if stripped)


def _named_requirement(line: str) -> Requirement:
    try:
        requirement: Final = Requirement(line)
    except InvalidRequirement:
        raise ValueError(f"Disallowed requirements line: {line.split()[0]}") from None
    if requirement.url is not None:
        raise ValueError(f"Disallowed requirements line: {requirement.name}")
    return requirement


def _canonical_requirements_text(parsed: Sequence[Requirement]) -> str:
    """The parsed requirements re-serialized for pip. pip decodes the file itself (PEP 263 coding declarations, BOM
    sniffing) and joins backslash continuations, so it could read the skill's raw bytes differently from how the
    validator judged them; it reads only this text instead."""
    return "".join(f"{requirement}\n" for requirement in parsed)


def _failed(error: str) -> "_SandboxExecution":
    return {"success": False, "output": "", "error": error, "files": []}


class SkillsSandboxExecutor:
    """
    Executes skill code in llm-sandbox Docker container.

    Responsibilities:
    - Create sandbox session with skill files
    - Install requirements
    - Execute model-generated code
    - Collect generated files (GIFs, images, etc.)
    """

    def __init__(
        self,
        timeout: int = 60,
        backend: str = "docker",
        image: str | None = None,
    ):
        """
        Initialize the sandbox executor.

        Args:
            timeout: Maximum execution time in seconds
            backend: Sandbox backend ("docker", "podman", "kubernetes")
            image: Custom Docker image (default: uses llm-sandbox default)
        """
        self.timeout = timeout
        self.backend = backend
        self.image = image
        self._session = None

    def execute(
        self,
        code: object,
        skill_files: dict[str, bytes],
        requirements: str | None = None,
    ) -> _SandboxExecution:
        """
        Execute code with skill files in sandbox.

        Args:
            code: Python code to execute
            skill_files: Dict mapping file paths to binary content
            requirements: Optional requirements.txt content

        Returns:
            {
                "success": bool,
                "output": str,
                "error": str (if failed),
                "files": [{"name": str, "content_base64": str, "mime_type": str}]
            }
        """
        try:
            from llm_sandbox import SandboxSession as _UntypedSandboxSession
        except ImportError:
            verbose_logger.error("SkillsSandboxExecutor: llm-sandbox not installed. Install `llm-sandbox`.")
            return _failed("llm-sandbox not installed. Install `llm-sandbox`.")

        # llm-sandbox ships no type information; its sessions are used through the _SandboxSession protocol.
        SandboxSession: Final[Callable[..., AbstractContextManager[_SandboxSession]]] = _UntypedSandboxSession

        # Validated on the host before any sandbox exists, so a refused install never starts a container. pip reads only
        # the canonical text re-serialized from the parsed requirements, never the skill's bytes (fork #280, C9.11).
        raw_requirements: Final = requirements or skill_files.get("requirements.txt", b"").decode(
            "utf-8", errors="replace"
        )
        try:
            parsed_requirements: Final = _parse_requirements(raw_requirements)
            safe_files: Final = _validated_skill_file_paths(skill_files)
        except ValueError as refused:
            verbose_logger.error("SkillsSandboxExecutor: %s", refused)
            return _failed(str(refused))

        # Model-generated code runs with no network. Only the pip install needs the package index, so it runs in its
        # own short-lived session whose sole input is the canonical requirements text; the installed packages are
        # copied out and that session is gone before any skill code runs. An operator's LITELLM_SANDBOX_NETWORK_MODE
        # applies to both sessions and is never widened.
        operator_network_mode: Final = os.getenv(_SANDBOX_NETWORK_MODE_ENV)
        session_kwargs: Final[dict[str, object]] = {"lang": "python", "verbose": False}
        if self.image:
            session_kwargs["image"] = self.image
        try:
            import tempfile

            with tempfile.TemporaryDirectory() as tmpdir:
                installed: Final = (
                    self._install_requirements(
                        SandboxSession(
                            **session_kwargs, runtime_configs={"network_mode": operator_network_mode or "bridge"}
                        ),
                        parsed_requirements,
                        tmpdir,
                    )
                    if parsed_requirements
                    else None
                )
                if installed is not None and not isinstance(installed, str):
                    return installed
                with SandboxSession(
                    **session_kwargs,
                    runtime_configs={"network_mode": operator_network_mode or "none"},
                ) as session:
                    return self._execute_in_session(session, code, safe_files, tmpdir, installed)
        except Exception as e:
            # The sandbox library's exceptions carry host paths (staging dirs, the docker socket): logged, not returned.
            verbose_logger.error("SkillsSandboxExecutor: Execution failed: %s", e)
            return _failed("Sandbox execution failed")

    def _install_requirements(
        self, install_session: AbstractContextManager[_SandboxSession], requirements: Sequence[Requirement], tmpdir: str
    ) -> str | _SandboxExecution:
        """pip-install the validated requirements in a session of their own, closed before any skill code runs; the
        host directory holding what it installed, or the failed install's result."""
        with install_session as session:
            return self._install_in_session(session, requirements, tmpdir)

    def _install_in_session(
        self, session: _SandboxSession, requirements: Sequence[Requirement], tmpdir: str
    ) -> str | _SandboxExecution:
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as f:
            f.write(_canonical_requirements_text(requirements))
            local_requirements_path: Final = f.name
        session.copy_to_runtime(local_requirements_path, f"{_SANDBOX_ROOT}/{_REQUIREMENTS_FILENAME}")
        os.unlink(local_requirements_path)
        install_result: Final = session.run(_PIP_INSTALL_CODE)
        if install_result.exit_code != 0:
            verbose_logger.debug("SkillsSandboxExecutor: Requirements installation failed")
            return {
                "success": False,
                "output": install_result.stdout or "",
                "error": install_result.stderr or "",
                "files": [],
            }
        verbose_logger.debug("SkillsSandboxExecutor: Installed requirements")
        session.copy_from_runtime(_SANDBOX_SITE, os.path.join(tmpdir, "installed"))
        return os.path.join(tmpdir, "installed", os.path.basename(_SANDBOX_SITE))

    def _execute_in_session(
        self,
        session: _SandboxSession,
        code: object,
        skill_files: Mapping[str, bytes],
        tmpdir: str,
        installed_site: str | None,
    ) -> _SandboxExecution:
        """Stage the installed packages and skill files in the network-isolated session, run the code and collect what
        it generated."""
        if installed_site is not None:
            session.copy_to_runtime(installed_site, _SANDBOX_SITE)
        staging_root: Final = os.path.abspath(os.path.join(tmpdir, "skill"))
        for path, content in skill_files.items():
            local_path = os.path.abspath(os.path.join(staging_root, path))
            if not local_path.startswith(staging_root + os.sep):
                verbose_logger.warning("SkillsSandboxExecutor: Skipping file with invalid path: %s", path)
                continue
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            with open(local_path, "wb") as f:
                f.write(content)
            session.copy_to_runtime(local_path, f"{_SANDBOX_ROOT}/{path}")

        verbose_logger.debug("SkillsSandboxExecutor: Copied %s files to sandbox", len(skill_files))

        wrapped_code: Final = f"""
import os
os.chdir('{_SANDBOX_ROOT}')
import sys
sys.path.insert(0, '{_SANDBOX_ROOT}')
sys.path.insert(0, '{_SANDBOX_SITE}')

{code}
"""
        result: Final = session.run(wrapped_code)

        success: Final = result.exit_code == 0
        output: Final = result.stdout or ""
        error: Final = result.stderr or ""

        if success:
            verbose_logger.debug("SkillsSandboxExecutor: Code execution succeeded")
        else:
            verbose_logger.debug("SkillsSandboxExecutor: Code execution failed with exit code %s", result.exit_code)
            verbose_logger.debug("SkillsSandboxExecutor: stderr: %s", error[:500] if error else "No stderr")
            verbose_logger.debug("SkillsSandboxExecutor: stdout: %s", output[:500] if output else "No stdout")

        # Collected while the session is open: copy_from_runtime needs the live container.
        generated_files: Final = self._collect_generated_files(session, skill_files)

        return {
            "success": success,
            "output": output,
            "error": error,
            "files": generated_files,
        }

    def _collect_generated_files(
        self,
        session: _SandboxSession,
        original_files: Mapping[str, bytes],
    ) -> list[_GeneratedFile]:
        """
        Collect files generated during execution.

        Looks for new files in /sandbox that weren't in the original skill files.
        Focuses on common output types: GIF, PNG, JPG, PDF, CSV, etc.

        Args:
            session: The sandbox session
            original_files: Original skill files (to exclude)

        Returns:
            List of generated files with base64 content
        """
        generated_files: Final[list[_GeneratedFile]] = []

        try:
            import tempfile

            # List files in /sandbox using Python code
            list_code: Final = """
import os
import json
files = []
for root, dirs, filenames in os.walk('/sandbox'):
    for f in filenames:
        if f.endswith(('.gif', '.png', '.jpg', '.jpeg', '.pdf', '.csv', '.json')):
            files.append(os.path.join(root, f))
print(json.dumps(files))
"""
            result: Final = session.run(list_code)

            if result.exit_code == 0 and result.stdout:
                for filepath in _listed_sandbox_paths(result.stdout.strip()):
                    # Get relative path
                    rel_path = filepath.replace("/sandbox/", "")

                    # Skip if it was an original file
                    if rel_path in original_files:
                        continue

                    # Copy file from sandbox using copy_from_runtime
                    with tempfile.NamedTemporaryFile(delete=False) as tmp:
                        tmp_path = tmp.name

                    try:
                        session.copy_from_runtime(filepath, tmp_path)

                        with open(tmp_path, "rb") as f:
                            content = f.read()

                        content_b64 = base64.b64encode(content).decode("utf-8")
                        generated_files.append(
                            {
                                "name": os.path.basename(filepath),
                                "path": rel_path,
                                "content_base64": content_b64,
                                "mime_type": self._get_mime_type(filepath),
                            }
                        )

                        verbose_logger.debug("SkillsSandboxExecutor: Collected generated file: %s", rel_path)
                    except Exception as e:
                        verbose_logger.warning("SkillsSandboxExecutor: Error copying file %s: %s", filepath, e)
                    finally:
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)

        except Exception as e:
            verbose_logger.warning("SkillsSandboxExecutor: Error collecting generated files: %s", e)

        return generated_files

    def _get_mime_type(self, filename: str) -> str:
        """Get MIME type for a file based on extension."""
        ext: Final = filename.lower().split(".")[-1]
        return {
            "gif": "image/gif",
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "pdf": "application/pdf",
            "csv": "text/csv",
            "json": "application/json",
            "txt": "text/plain",
        }.get(ext, "application/octet-stream")
