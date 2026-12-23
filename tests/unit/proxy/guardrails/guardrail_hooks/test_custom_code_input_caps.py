"""The custom-code guardrail's regex and JSON primitives refuse oversized or over-deep inputs before doing the work
(fork #280)."""

import json

import pytest

from litellm.proxy.guardrails.guardrail_hooks.custom_code import primitives


@pytest.mark.parametrize(
    ("call", "refused"),
    [
        pytest.param(lambda text, pattern: primitives.regex_match(text, pattern), False, id="regex_match"),
        pytest.param(lambda text, pattern: primitives.regex_match_all(text, pattern), False, id="regex_match_all"),
        pytest.param(lambda text, pattern: primitives.regex_find_all(text, pattern), [], id="regex_find_all"),
    ],
)
def test_regex_primitives_refuse_oversized_text_or_pattern(call, refused) -> None:
    big_text = "a" * (primitives._MAX_REGEX_TEXT_CHARS + 1)
    big_pattern = "a" * (primitives._MAX_REGEX_PATTERN_CHARS + 1)

    assert call(big_text, "a") == refused
    assert call("a", big_pattern) == refused
    assert call("a", "a") != refused


def test_regex_replace_returns_oversized_text_unchanged() -> None:
    big_text = "a" * (primitives._MAX_REGEX_TEXT_CHARS + 1)

    assert primitives.regex_replace(big_text, "a", "b") is big_text
    assert primitives.regex_replace("aa", "a", "b") == "bb"


def test_json_parse_refuses_oversized_input() -> None:
    big = json.dumps(["x" * primitives._MAX_JSON_CHARS])

    assert primitives.json_parse(big) is None
    assert primitives.json_parse('{"a": 1}') == {"a": 1}


def _nested_schema(depth: int) -> dict[str, object]:
    schema: dict[str, object] = {"type": "object"}
    for _ in range(depth):
        schema = {"type": "object", "properties": {"x": schema}}
    return schema


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(_nested_schema(primitives._MAX_JSON_SCHEMA_DEPTH + 1), id="too-deep"),
        pytest.param({"type": "object", "description": "x" * primitives._MAX_JSON_SCHEMA_CHARS}, id="too-large"),
        pytest.param(["not", "an", "object"], id="not-an-object"),
    ],
)
def test_json_schema_valid_refuses_a_schema_outside_the_caps(schema: object) -> None:
    assert primitives.json_schema_valid({}, schema) is False  # pyright: ignore[reportArgumentType]  # refused shapes


def test_json_schema_valid_still_validates_a_schema_within_the_caps() -> None:
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "string"}}}

    assert primitives.json_schema_valid({"a": "x"}, schema) is True
    assert primitives.json_schema_valid({}, schema) is False
