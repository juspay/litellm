import asyncio
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.integrations.gcs_bucket import gcs_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object
from litellm.proxy._types import ProxyChatCompletionRequest

_NOW: Final = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc)


@pytest.fixture
def uploaded(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: Final[list[dict[str, object]]] = []

    async def _send(*args: object, **kwargs: object) -> object:
        calls.append(dict(kwargs))
        return object()

    async def _headers(*args: object, **kwargs: object) -> dict[str, str]:
        return {"Authorization": "Bearer token"}

    base: Final = type(gcs_logger.logger_instance.gcs_base)
    monkeypatch.setattr(base, "_log_json_data_on_gcs", _send)
    monkeypatch.setattr(base, "construct_request_headers", _headers)
    return calls


@pytest.fixture
def logger(monkeypatch: pytest.MonkeyPatch) -> gcs_logger.ProductionGCSLogger:
    monkeypatch.setenv("GCS_SUCCESS_BUCKET_NAME", "success-bucket")
    monkeypatch.setenv("GCS_ERROR_BUCKET_NAME", "error-bucket")
    monkeypatch.delenv("GCS_PATH_SERVICE_ACCOUNT", raising=False)
    return gcs_logger.ProductionGCSLogger()


def _decoded_upload(call: dict[str, object]) -> Mapping[str, object]:
    decoded: Final = loads_json_object(str(call["logging_payload"]))
    assert decoded is not None
    return decoded


def _nested(payload: Mapping[str, object], outer: str, inner: str) -> object:
    block: Final = as_str_mapping(payload[outer])
    assert block is not None
    return block[inner]


def _response() -> object:
    return SimpleNamespace(
        id="chatcmpl-1",
        model="gpt-4o-2024-08-06",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="hi", tool_calls=None, function_call=None, reasoning_content=None),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=5, total_tokens=8),
    )


def _log_success(logger: gcs_logger.ProductionGCSLogger, kwargs: dict[str, object]) -> None:
    asyncio.run(
        logger.async_log_success_event(kwargs=kwargs, response_obj=_response(), start_time=100.0, end_time=102.5)
    )


def _log_failure(logger: gcs_logger.ProductionGCSLogger, kwargs: dict[str, object], error: object) -> None:
    asyncio.run(logger.async_log_failure_event(kwargs=kwargs, response_obj=error, start_time=100.0, end_time=101.0))


def test_a_success_is_uploaded_into_the_success_bucket_partitioned_by_date(
    logger: gcs_logger.ProductionGCSLogger, uploaded: list[dict[str, object]]
) -> None:
    _log_success(logger, {"model": "gpt-4o", "litellm_params": {"metadata": {}}})

    assert len(uploaded) == 1
    assert uploaded[0]["bucket_name"] == "success-bucket"
    assert str(uploaded[0]["object_name"]).startswith("success/date=")
    assert str(uploaded[0]["object_name"]).endswith(".json")


def test_a_failure_goes_to_the_error_bucket_and_keeps_the_error_text(
    logger: gcs_logger.ProductionGCSLogger, uploaded: list[dict[str, object]]
) -> None:
    _log_failure(
        logger,
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello there"}], "litellm_params": {}},
        RuntimeError("provider said no"),
    )

    assert len(uploaded) == 1
    assert uploaded[0]["bucket_name"] == "error-bucket"
    assert str(uploaded[0]["object_name"]).startswith("failure/date=")
    payload: Final = _decoded_upload(uploaded[0])
    assert _nested(payload, "error", "type") == "RuntimeError"
    assert "provider said no" in str(_nested(payload, "error", "message"))
    assert json.loads(str(_nested(payload, "request", "first_message"))) == [{"role": "user", "content": "hello there"}]


def test_the_object_name_date_matches_the_date_stamped_into_the_payload(
    logger: gcs_logger.ProductionGCSLogger, uploaded: list[dict[str, object]]
) -> None:
    _log_success(logger, {"model": "gpt-4o", "litellm_params": {"metadata": {}}})

    object_name: Final = str(uploaded[0]["object_name"])
    payload: Final = _decoded_upload(uploaded[0])
    assert object_name.split("date=", 1)[1].split("/", 1)[0] == str(payload["timestamp_iso"])[:10]


def test_the_object_name_carries_the_given_date_and_the_correlation_id() -> None:
    name: Final = gcs_logger.upload_object_name(log_type="success", correlation_id="abc-123", now=_NOW)

    assert name == "success/date=2026-03-04/05-06-07_abc-123.json"


def test_the_session_id_prefers_the_request_param_over_the_metadata_copy() -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs={
            "model": "gpt-4o",
            "litellm_params": {"litellm_session_id": "from-params", "metadata": {"session_id": "from-metadata"}},
        },
        response_obj=_response(),
        start_time=100.0,
        end_time=102.5,
        now=_NOW,
    )

    assert payload["litellm_session_id"] == "from-params"


def test_the_session_id_falls_back_to_the_request_kwargs() -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs={"model": "gpt-4o", "litellm_session_id": "from-kwargs", "litellm_params": {"metadata": {}}},
        response_obj=_response(),
        start_time=100.0,
        end_time=102.5,
        now=_NOW,
    )

    assert payload["litellm_session_id"] == "from-kwargs"


@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
def test_the_request_user_is_read_from_either_metadata_key(metadata_key: str) -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs={
            "model": "gpt-4o",
            "litellm_params": {metadata_key: {"user_api_key_user_email": "someone@example.com"}},
        },
        response_obj=_response(),
        start_time=100.0,
        end_time=102.5,
        now=_NOW,
    )

    assert payload["user"]["email"] == "someone@example.com"


@pytest.mark.parametrize("request_key", ["messages", "input"])
def test_a_failure_captures_the_request_on_both_the_chat_and_responses_shapes(request_key: str) -> None:
    payload: Final = gcs_logger.error_payload(
        kwargs={
            "model": "gpt-4o",
            request_key: [{"role": "user", "content": "the prompt"}],
            "litellm_params": {},
        },
        response_obj=RuntimeError("boom"),
        start_time=100.0,
        end_time=101.0,
        now=_NOW,
    )

    assert payload["request"]["messages_count"] == 1
    assert json.loads(payload["request"]["first_message"]) == [{"role": "user", "content": "the prompt"}]


def test_the_department_comes_from_the_user_metadata_when_the_caller_sets_one() -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs={
            "model": "gpt-4o",
            "litellm_params": {"metadata": {"user_api_key_metadata": {"department": "platform"}}},
        },
        response_obj=_response(),
        start_time=100.0,
        end_time=102.5,
        now=_NOW,
    )

    assert payload["user"]["department"] == "platform"


def test_a_request_without_metadata_still_produces_a_complete_payload() -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs={"model": "gpt-4o"}, response_obj=_response(), start_time=None, end_time=None, now=_NOW
    )

    assert payload["user"] == {"email": None, "user_id": None, "team_alias": None, "department": "unknown"}
    assert payload["timing"]["duration_seconds"] is None
    assert payload["usage"] == {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}


def test_the_reported_duration_is_the_difference_between_the_two_timestamps() -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs={"model": "gpt-4o", "litellm_params": {"metadata": {}}},
        response_obj=_response(),
        start_time=datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
        end_time=datetime(2026, 1, 1, 10, 0, 3, tzinfo=timezone.utc),
        now=_NOW,
    )

    assert payload["timing"]["duration_seconds"] == 3.0


def test_a_response_without_choices_still_logs_the_request() -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs={"model": "gpt-4o", "litellm_params": {"metadata": {}}},
        response_obj=object(),
        start_time=100.0,
        end_time=102.5,
        now=_NOW,
    )

    assert payload["response"] == {}
    assert payload["correlation_id"]


def test_an_unpriceable_response_is_logged_with_a_zero_cost() -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs={"model": "gpt-4o", "litellm_params": {"metadata": {}}},
        response_obj=object(),
        start_time=100.0,
        end_time=102.5,
        now=_NOW,
    )

    assert payload["cost"] == 0


def test_a_failure_logs_the_full_serialized_request_without_truncation() -> None:
    long_prompt: Final = "x" * 500
    messages: Final = [{"role": "user", "content": long_prompt}, {"role": "assistant", "content": "second"}]
    payload: Final = gcs_logger.error_payload(
        kwargs={"model": "gpt-4o", "messages": messages, "litellm_params": {}},
        response_obj=RuntimeError("boom"),
        start_time=100.0,
        end_time=101.0,
        now=_NOW,
    )

    assert json.loads(payload["request"]["first_message"]) == messages
    assert payload["request"]["messages_count"] == 2


@pytest.mark.parametrize(
    ("kwargs", "expected_email"),
    [
        ({"model": "gpt-4o", "litellm_params": {"metadata": {"user_email": "meta@example.com"}}}, "meta@example.com"),
        (
            {
                "model": "gpt-4o",
                "litellm_params": {
                    "metadata": {"trace_id": "t1"},
                    "litellm_metadata": {"user_api_key_user_email": "lmeta@example.com"},
                },
            },
            "lmeta@example.com",
        ),
        ({"model": "gpt-4o", "user_email": "kwarg@example.com", "litellm_params": {}}, "kwarg@example.com"),
        (
            {"model": "gpt-4o", "metadata": {"user_api_key_user_email": "kwmeta@example.com"}, "litellm_params": {}},
            "kwmeta@example.com",
        ),
    ],
)
def test_user_email_resolves_across_metadata_and_kwargs_fallbacks(
    kwargs: dict[str, object], expected_email: str
) -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs=kwargs,
        response_obj=_response(),
        start_time=100.0,
        end_time=102.5,
        now=_NOW,
    )

    assert payload["user"]["email"] == expected_email


def test_missing_email_does_not_leak_raw_kwargs_into_success_payload() -> None:
    payload: Final = gcs_logger.success_payload(
        kwargs={"model": "gpt-4o", "api_key": "sk-secret", "litellm_params": {}},
        response_obj=_response(),
        start_time=100.0,
        end_time=102.5,
        now=_NOW,
    )

    assert payload["user"]["email"] is None
    assert "litellm_kwargs" not in payload


@pytest.mark.parametrize(
    ("header_name", "header_value"),
    [
        ("x-litellm-disable-logging", "true"),
        ("x-litellm-disable-logging", "TRUE"),
        ("x-litellm-disable-logging", " True "),
        ("X-LiteLLM-Disable-Logging", "true"),
    ],
)
def test_disable_logging_header_skips_success_and_error_uploads(
    logger: gcs_logger.ProductionGCSLogger,
    uploaded: list[dict[str, object]],
    header_name: str,
    header_value: str,
) -> None:
    kwargs: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "litellm_params": {"proxy_server_request": {"headers": {header_name: header_value}}},
    }

    _log_success(logger, kwargs)
    _log_failure(logger, kwargs, RuntimeError("boom"))

    assert uploaded == []


def test_non_true_disable_logging_header_still_uploads(
    logger: gcs_logger.ProductionGCSLogger, uploaded: list[dict[str, object]]
) -> None:
    kwargs: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "litellm_params": {"proxy_server_request": {"headers": {"x-litellm-disable-logging": "false"}}},
    }

    _log_success(logger, kwargs)

    assert len(uploaded) == 1


def test_rl_training_fields_are_captured_from_response() -> None:
    class _ModelDumpLogprobs:
        def model_dump(self) -> dict[str, object]:
            return {"content": [{"token": "hi", "logprob": -0.1}]}

    response: Final = SimpleNamespace(
        id="chatcmpl-rl",
        model="vllm-model",
        prompt_token_ids=[11, 22, 33],
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                logprobs=_ModelDumpLogprobs(),
                token_ids=[44, 55],
                provider_specific_fields={"router_id": "worker-1"},
                message=SimpleNamespace(content="hi", tool_calls=None, function_call=None, reasoning_content=None),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )

    payload: Final = gcs_logger.success_payload(
        kwargs={"model": "vllm-model", "litellm_params": {}},
        response_obj=response,
        start_time=100.0,
        end_time=101.0,
        now=_NOW,
    )

    assert payload.get("prompt_token_ids") == [11, 22, 33]
    assert payload["response"]["logprobs"] == {"content": [{"token": "hi", "logprob": -0.1}]}
    assert payload["response"]["token_ids"] == [44, 55]
    assert payload["response"]["provider_specific_fields"] == {"router_id": "worker-1"}


def test_token_ids_falls_back_to_provider_specific_fields_and_broken_logprobs_stringifies() -> None:
    class _ToDictLogprobs:
        def to_dict(self) -> dict[str, object]:
            return {"tokens": ["a"]}

    class _BrokenLogprobs:
        def model_dump(self) -> dict[str, object]:
            raise RuntimeError("bad logprobs")

        def __str__(self) -> str:
            return "broken-logprobs-str"

    to_dict_response: Final = SimpleNamespace(
        id="chatcmpl-rl-todict",
        model="vllm-model",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                logprobs=_ToDictLogprobs(),
                message=SimpleNamespace(content="hi", tool_calls=None, function_call=None, reasoning_content=None),
            )
        ],
    )
    to_dict_payload: Final = gcs_logger.success_payload(
        kwargs={"model": "vllm-model", "litellm_params": {}},
        response_obj=to_dict_response,
        start_time=100.0,
        end_time=101.0,
        now=_NOW,
    )
    assert to_dict_payload["response"]["logprobs"] == {"tokens": ["a"]}

    response: Final = SimpleNamespace(
        id="chatcmpl-rl2",
        model="vllm-model",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                logprobs=_BrokenLogprobs(),
                provider_specific_fields={"token_ids": [77, 88]},
                message=SimpleNamespace(content="hi", tool_calls=None, function_call=None, reasoning_content=None),
            )
        ],
    )

    payload: Final = gcs_logger.success_payload(
        kwargs={"model": "vllm-model", "litellm_params": {}},
        response_obj=response,
        start_time=100.0,
        end_time=101.0,
        now=_NOW,
    )

    assert "prompt_token_ids" not in payload
    assert payload["response"]["logprobs"] == "broken-logprobs-str"
    assert payload["response"]["token_ids"] == [77, 88]


def test_proxy_chat_completion_request_accepts_return_token_ids() -> None:
    req: Final = ProxyChatCompletionRequest(
        model="vllm-model",
        messages=[{"role": "user", "content": "hi"}],
        return_token_ids=True,
    )

    assert req.return_token_ids is True
    assert "return_token_ids" in ProxyChatCompletionRequest.model_fields
    properties: Final = as_str_mapping(ProxyChatCompletionRequest.model_json_schema().get("properties")) or {}
    assert "return_token_ids" in properties


def test_nothing_is_uploaded_when_the_bucket_for_that_outcome_is_unset(
    monkeypatch: pytest.MonkeyPatch, uploaded: list[dict[str, object]]
) -> None:
    monkeypatch.setenv("GCS_SUCCESS_BUCKET_NAME", "success-bucket")
    monkeypatch.delenv("GCS_ERROR_BUCKET_NAME", raising=False)
    configured: Final = gcs_logger.ProductionGCSLogger()

    _log_failure(configured, {"model": "gpt-4o", "litellm_params": {}}, RuntimeError("boom"))

    assert uploaded == []


def test_a_failure_payload_redacts_secrets_even_when_pii_redaction_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GCS_REDACT_PII", raising=False)
    secret: Final = "sk-" + "proj-" + "0123456789abcdefghijklmnopqrstuvwxyz"
    kwargs: Final = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": f"my key is api_key={secret}"}],
        "litellm_params": {"api_base": f"https://proxy.example.com/v1?api_key={secret}", "metadata": {}},
        "exception": f"AuthenticationError: Incorrect API key provided: {secret}",
        "traceback_exception": f"Traceback ... Bearer {secret}",
    }

    payload: Final = gcs_logger.error_payload(
        kwargs, Exception(f"401 for api_key={secret}"), None, None, datetime(2026, 12, 23, tzinfo=timezone.utc)
    )

    assert secret not in gcs_logger.redacted_body(payload)
    assert payload["model"]["api_base"] is not None
    assert payload["error"]["type"] == "Exception"
