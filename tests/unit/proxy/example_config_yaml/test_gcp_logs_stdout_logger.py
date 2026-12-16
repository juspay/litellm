import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.example_config_yaml.gcp_logs_stdout_logger import (
    REDACTED,
    GCPLogsStdoutLogger,
    GCPStdoutLoggerSettings,
    Severity,
    redact,
)
from litellm.proxy.types_utils.utils import get_instance_fn

START: Final = datetime(2026, 12, 17, 10, 0, 0, tzinfo=timezone.utc)
END: Final = datetime(2026, 12, 17, 10, 0, 1, 500000, tzinfo=timezone.utc)


def _entries(out: str) -> tuple[dict[str, object], ...]:
    return tuple(json.loads(line) for line in out.splitlines())


def _call_kwargs(call_id: str = "call-1") -> dict[str, object]:
    return {
        "model": "gpt-4o",
        "custom_llm_provider": "openai",
        "litellm_call_id": call_id,
        "litellm_session_id": "session-1",
        "api_key": "sk-live-secret",
        "cache_hit": True,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
                ],
            }
        ],
        "litellm_params": {
            "metadata": {
                "model_group": "gpt-4o-group",
                "user_api_key_user_id": "user-1",
                "user_api_key_team_id": "team-1",
                "user_api_key_alias": "ci-key",
                "user_api_key_hash": "hashed-key",
            }
        },
    }


def _response() -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-4o",
        choices=[{"message": {"role": "assistant", "content": "a cat"}}],
        usage={"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
    )


def _logger(**overrides: bool | float | Severity) -> GCPLogsStdoutLogger:
    return GCPLogsStdoutLogger(GCPStdoutLoggerSettings(**overrides))


def test_the_configured_callback_path_loads_the_shared_instance():
    config_path: Final = Path(litellm.__file__).parent / "proxy" / "example_config_yaml" / "config.yaml"

    instance: Final = get_instance_fn("gcp_logs_stdout_logger.gcp_logger", config_file_path=str(config_path))

    assert isinstance(instance, CustomLogger)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, GCPStdoutLoggerSettings()),
        (
            {
                "GCP_LOGGER_ENABLED": "FALSE",
                "GCP_LOGGER_LOG_LEVEL": "error",
                "GCP_LOGGER_INCLUDE_HEADERS": "True",
                "GCP_LOGGER_SAMPLE_RATE": "0.25",
            },
            GCPStdoutLoggerSettings(enabled=False, min_severity=Severity.ERROR, include_headers=True, sample_rate=0.25),
        ),
        ({"GCP_LOGGER_LOG_LEVEL": "verbose"}, GCPStdoutLoggerSettings(min_severity=Severity.INFO)),
    ],
)
def test_settings_are_read_from_the_environment(env, expected):
    assert GCPStdoutLoggerSettings.from_env(env) == expected


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "Authorization",
        "x-api-key",
        "X-Goog-Api-Key",
        "api-key",
        "aws_secret_access_key",
        "client_secret",
        "access_token",
        "secret_fields",
        "vertex_credentials",
        "user_api_key_hash",
    ],
)
def test_secret_keys_are_redacted_at_any_depth(key):
    assert redact({"outer": [{key: "value"}]}) == {"outer": [{key: REDACTED}]}


@pytest.mark.parametrize(
    "key", ["prompt_tokens", "max_tokens", "total_tokens", "user_api_key_user_id", "user_api_key_alias", "model"]
)
def test_non_secret_keys_are_kept(key):
    assert redact({key: "value"}) == {key: "value"}


@pytest.mark.asyncio
async def test_success_entry_carries_request_response_usage_and_identity(capsys):
    await _logger().async_log_success_event(_call_kwargs(), _response(), START, END)

    out: Final = capsys.readouterr().out
    (entry,) = _entries(out)
    assert "sk-live-secret" not in out and "hashed-key" not in out
    assert entry["severity"] == "INFO"
    assert entry["logType"] == "request_success"
    assert entry["requestId"] == "call-1"
    assert entry["sessionId"] == "session-1"
    assert entry["modelInfo"] == {
        "model": "gpt-4o",
        "customLlmProvider": "openai",
        "modelGroup": "gpt-4o-group",
        "apiBase": None,
        "deployment": None,
    }
    assert entry["userInfo"] == {
        "endUser": None,
        "userApiKeyUserId": "user-1",
        "userApiKeyTeamId": "team-1",
        "userApiKeyEndUserId": None,
        "userApiKeyAlias": "ci-key",
    }
    assert entry["performance"] == {"durationMs": 1500.0, "cached": True}
    assert entry["usage"] == {
        "promptTokens": 7,
        "completionTokens": 2,
        "totalTokens": 9,
        "promptTokensDetails": None,
        "completionTokensDetails": None,
    }
    assert entry["labels"] == {"eventType": "request_success", "model": "gpt-4o", "hasImages": True}
    assert entry["response"]["choices"][0]["message"]["content"] == "a cat"
    assert entry["request"]["api_key"] == REDACTED
    assert datetime.fromisoformat(entry["timestamp"]).utcoffset() is not None


@pytest.mark.asyncio
async def test_failure_entry_is_an_error_naming_the_exception(capsys):
    await _logger().async_log_failure_event(_call_kwargs(), ConnectionError("upstream reset"), START, END)

    (entry,) = _entries(capsys.readouterr().out)
    assert entry["severity"] == "ERROR"
    assert entry["logType"] == "request_failure"
    assert entry["message"] == "LiteLLM request failed: upstream reset"
    assert entry["error"]["message"] == "upstream reset"
    assert entry["error"]["type"] == "ConnectionError"
    assert entry["labels"]["errorType"] == "ConnectionError"
    assert entry["performance"] == {"durationMs": 1500.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(("include_headers", "expected_headers"), [(True, {"authorization": REDACTED}), (False, None)])
async def test_pre_call_hook_logs_without_changing_the_request(capsys, include_headers, expected_headers):
    data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "litellm_call_id": "call-1",
        "headers": {"authorization": "Bearer sk-live-secret"},
        "messages": [{"role": "user", "content": "hi"}],
    }
    before: Final = json.dumps(data)

    result: Final = await _logger(include_headers=include_headers).async_pre_call_hook(
        user_api_key_dict=None, cache=None, data=data, call_type="acompletion"
    )

    (entry,) = _entries(capsys.readouterr().out)
    assert result is None
    assert json.dumps(data) == before
    assert entry["logType"] == "provider_request_sent"
    assert entry["callType"] == "acompletion"
    assert entry["headers"] == expected_headers
    assert entry["labels"]["hasImages"] is False


@pytest.mark.asyncio
async def test_sampling_keeps_or_drops_every_entry_of_a_request_together(capsys):
    logger: Final = _logger(sample_rate=0.5)
    call_ids: Final = tuple(f"call-{index}" for index in range(200))

    for call_id in call_ids:
        await logger.async_pre_call_hook(
            user_api_key_dict=None, cache=None, data=_call_kwargs(call_id), call_type="acompletion"
        )
        await logger.async_log_success_event(_call_kwargs(call_id), _response(), START, END)

    logged: Final = tuple(entry["requestId"] for entry in _entries(capsys.readouterr().out))
    assert all(logged.count(call_id) in (0, 2) for call_id in call_ids)
    assert 60 < len(set(logged)) < 140


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "expected_log_types"),
    [
        ({"sample_rate": 0.0}, []),
        ({"enabled": False}, []),
        ({"min_severity": Severity.ERROR}, ["request_failure"]),
        ({}, ["request_success", "request_failure"]),
    ],
)
async def test_disabled_sampled_out_and_below_level_entries_are_not_written(capsys, settings, expected_log_types):
    logger: Final = _logger(**settings)

    await logger.async_log_success_event(_call_kwargs(), _response(), START, END)
    await logger.async_log_failure_event(_call_kwargs(), ValueError("bad"), START, END)

    assert [entry["logType"] for entry in _entries(capsys.readouterr().out)] == expected_log_types


@pytest.mark.asyncio
async def test_an_unserializable_request_still_logs_the_entry(capsys):
    cyclic: Final[dict[str, object]] = {"model": "gpt-4o", "litellm_call_id": "call-1"}
    cyclic["self"] = cyclic

    await _logger().async_log_success_event(cyclic, _response(), START, END)

    (entry,) = _entries(capsys.readouterr().out)
    assert entry["request"] == "[unserializable: ValueError]"
    assert entry["requestId"] == "call-1"
    assert entry["usage"]["totalTokens"] == 9
