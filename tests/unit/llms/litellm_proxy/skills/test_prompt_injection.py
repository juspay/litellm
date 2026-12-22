from typing import Final

import pytest

from litellm.llms.litellm_proxy.skills.prompt_injection import SkillPromptInjectionHandler
from litellm.proxy._types import LiteLLM_SkillsTable

NO_ARGUMENTS_SCHEMA: Final = {"type": "object", "properties": {}, "required": []}
SQL_ARGUMENTS_SCHEMA: Final = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
}


@pytest.mark.parametrize(
    ("skill", "expected"),
    [
        pytest.param(
            LiteLLM_SkillsTable(
                skill_id="translate-file v2",
                display_title="Document Translator",
                description="Converts files between languages",
                instructions="Translate the uploaded document",
            ),
            {
                "name": "translate_file_v2",
                "description": "Translate the uploaded document",
                "input_schema": NO_ARGUMENTS_SCHEMA,
            },
            id="instructions-describe-the-tool-and-the-id-becomes-a-function-name",
        ),
        pytest.param(
            LiteLLM_SkillsTable(
                skill_id="warehouse_sql",
                display_title="Warehouse SQL Analyst",
                description="Runs SQL against the inventory database",
                metadata={"parameters": SQL_ARGUMENTS_SCHEMA},
            ),
            {
                "name": "warehouse_sql",
                "description": "Runs SQL against the inventory database",
                "input_schema": SQL_ARGUMENTS_SCHEMA,
            },
            id="metadata-parameters-become-the-input-schema",
        ),
        pytest.param(
            LiteLLM_SkillsTable(
                skill_id="trip-planner",
                display_title="Trip Planner",
                metadata={"parameters": "not a schema"},
            ),
            {"name": "trip_planner", "description": "Trip Planner", "input_schema": NO_ARGUMENTS_SCHEMA},
            id="non-dict-parameters-keep-the-no-arguments-schema",
        ),
        pytest.param(
            LiteLLM_SkillsTable(skill_id="bare"),
            {"name": "bare", "description": "Skill: bare", "input_schema": NO_ARGUMENTS_SCHEMA},
            id="a-skill-with-no-text-is-described-by-its-id",
        ),
    ],
)
def test_convert_skill_to_anthropic_tool_builds_the_messages_api_tool(
    skill: LiteLLM_SkillsTable, expected: dict[str, object]
) -> None:
    assert SkillPromptInjectionHandler().convert_skill_to_anthropic_tool(skill) == expected


@pytest.mark.parametrize(
    ("instructions", "expected_description"),
    [
        ("x" * 1024, "x" * 1024),
        ("x" * 1025, "x" * 1021 + "..."),
    ],
)
def test_convert_skill_to_anthropic_tool_caps_the_description_at_1024_characters(
    instructions: str, expected_description: str
) -> None:
    tool = SkillPromptInjectionHandler().convert_skill_to_anthropic_tool(
        LiteLLM_SkillsTable(skill_id="long-instructions", instructions=instructions)
    )

    assert tool["description"] == expected_description


def _zip_skill(entries: dict[str, bytes]) -> LiteLLM_SkillsTable:
    import io
    import zipfile

    buffer: Final = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return LiteLLM_SkillsTable(skill_id="sk-1", file_content=buffer.getvalue())


def test_extract_all_files_strips_the_skill_folder_prefix() -> None:
    files: Final = SkillPromptInjectionHandler().extract_all_files(
        _zip_skill({"slack-gif-creator/core/main.py": b"print('hi')"})
    )

    assert files == {"core/main.py": b"print('hi')"}


@pytest.mark.parametrize(
    "unsafe_entry",
    [
        pytest.param("skill/../../etc/passwd", id="climbs-out"),
        pytest.param("skill/a/../../escape.txt", id="climbs-out-after-a-segment"),
        pytest.param("skill/a/../b.txt", id="normalizes-to-another-path"),
        pytest.param("skill/core\\evil.py", id="backslash"),
        pytest.param("skill/C:/windows/temp/evil.bat", id="drive-letter"),
        pytest.param("skill/C:\\abs", id="drive-letter-backslash"),
        pytest.param("skill//abs.txt", id="absolute"),
    ],
)
def test_extract_all_files_keeps_only_entries_the_sandbox_would_accept(unsafe_entry: str) -> None:
    """Extraction applies the sandbox's own path predicate, and refuses a name that normalizes to a different path
    (fork #280, C9.11)."""
    files: Final = SkillPromptInjectionHandler().extract_all_files(
        _zip_skill({unsafe_entry: b"bad", "skill/ok.txt": b"fine"})
    )

    assert files == {"ok.txt": b"fine"}


@pytest.mark.parametrize(
    ("path", "safe"),
    [
        ("core/main.py", True),
        ("README.md", True),
        ("core\\evil.py", False),
        ("core\x00evil.py", False),
        ("../escape.txt", False),
        ("a/../../escape.txt", False),
        ("/abs/path.txt", False),
        ("C:/windows/temp/x.bat", False),
        ("C:\\abs", False),
        ("", False),
    ],
)
def test_the_shared_skill_path_predicate(path: str, safe: bool) -> None:
    from litellm.llms.litellm_proxy.skills.sandbox_executor import is_safe_skill_file_path

    assert is_safe_skill_file_path(path) is safe
