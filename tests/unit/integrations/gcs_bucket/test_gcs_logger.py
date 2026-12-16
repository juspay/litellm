import asyncio
from collections.abc import Mapping
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.integrations.gcs_bucket import gcs_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object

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
    assert _nested(payload, "request", "first_message") == "hello there"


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
    assert payload["request"]["first_message"] == "the prompt"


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


def test_the_first_message_excerpt_is_capped_at_a_hundred_characters() -> None:
    payload: Final = gcs_logger.error_payload(
        kwargs={"model": "gpt-4o", "messages": [{"role": "user", "content": "x" * 500}], "litellm_params": {}},
        response_obj=RuntimeError("boom"),
        start_time=100.0,
        end_time=101.0,
        now=_NOW,
    )

    assert payload["request"]["first_message"] == "x" * 100


def test_nothing_is_uploaded_when_the_bucket_for_that_outcome_is_unset(
    monkeypatch: pytest.MonkeyPatch, uploaded: list[dict[str, object]]
) -> None:
    monkeypatch.setenv("GCS_SUCCESS_BUCKET_NAME", "success-bucket")
    monkeypatch.delenv("GCS_ERROR_BUCKET_NAME", raising=False)
    configured: Final = gcs_logger.ProductionGCSLogger()

    _log_failure(configured, {"model": "gpt-4o", "litellm_params": {}}, RuntimeError("boom"))

    assert uploaded == []
