"""Structured JSON request/response logs on stdout for GCP Cloud Logging.

    litellm_settings:
        callbacks:
            - gcp_logs_stdout_logger.gcp_logger

Configured by GCP_LOGGER_ENABLED, GCP_LOGGER_LOG_LEVEL, GCP_LOGGER_INCLUDE_HEADERS and GCP_LOGGER_SAMPLE_RATE.
"""

import hashlib
import json
import os
import sys
import traceback
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntEnum
from typing import Final

from pydantic import BaseModel, JsonValue, TypeAdapter
from pydantic_core import PydanticSerializationError

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger

REDACTED: Final = "[REDACTED]"

_JSON: Final = TypeAdapter(JsonValue)

_SECRET_KEYS: Final = frozenset(
    {
        "authorization",
        "proxy_authorization",
        "www_authenticate",
        "cookie",
        "set_cookie",
        "password",
        "secret",
        "secret_fields",
        "token",
        "credentials",
        "private_key",
        "user_api_key",
        "user_api_key_hash",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_role_arn",
        "azure_client_id",
        "azure_tenant_id",
        "vertex_project",
        "vertex_location",
        "service_account_key",
    }
)
_SECRET_SUFFIXES: Final = ("api_key", "_secret", "_password", "_token", "_credentials", "_private_key")

_SESSION_ID_PATHS: Final = (
    ("litellm_session_id",),
    ("litellm_trace_id",),
    ("metadata", "session_id"),
    ("metadata", "requester_metadata", "session_id"),
    ("litellm_params", "metadata", "session_id"),
    ("litellm_params", "metadata", "requester_metadata", "session_id"),
)


class Severity(IntEnum):
    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40


@dataclass(frozen=True, slots=True)
class GCPStdoutLoggerSettings:
    enabled: bool = True
    min_severity: Severity = Severity.INFO
    include_headers: bool = False
    sample_rate: float = 1.0

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "GCPStdoutLoggerSettings":
        return cls(
            enabled=env.get("GCP_LOGGER_ENABLED", "true").lower() == "true",
            min_severity=Severity.__members__.get(env.get("GCP_LOGGER_LOG_LEVEL", "INFO").upper(), Severity.INFO),
            include_headers=env.get("GCP_LOGGER_INCLUDE_HEADERS", "false").lower() == "true",
            sample_rate=float(env.get("GCP_LOGGER_SAMPLE_RATE", "1.0")),
        )


def is_secret_key(key: str) -> bool:
    normalized: Final = key.lower().replace("-", "_")
    return normalized in _SECRET_KEYS or normalized.endswith(_SECRET_SUFFIXES)


def redact(value: JsonValue) -> JsonValue:
    match value:
        case dict():
            return {key: REDACTED if is_secret_key(key) else redact(item) for key, item in value.items()}
        case list():
            return [redact(item) for item in value]
        case _:
            return value


def json_body(value: object) -> JsonValue:
    try:
        serialized: Final = value.model_dump_json() if isinstance(value, BaseModel) else json.dumps(value, default=str)
        return redact(_JSON.validate_json(serialized))
    except (TypeError, ValueError, PydanticSerializationError) as e:
        return f"[unserializable: {type(e).__name__}]"


def lookup(value: JsonValue, path: tuple[str, ...]) -> JsonValue:
    if not path:
        return value
    if not isinstance(value, dict):
        return None
    return lookup(value.get(path[0]), path[1:])


def _first_present(body: JsonValue, paths: tuple[tuple[str, ...], ...]) -> JsonValue:
    return next((found for path in paths if (found := lookup(body, path)) not in (None, "")), None)


def _metadata(body: JsonValue, key: str) -> JsonValue:
    return _first_present(body, (("litellm_params", "metadata", key), ("metadata", key)))


def session_id(body: JsonValue) -> str | None:
    found: Final = _first_present(body, _SESSION_ID_PATHS)
    return None if found is None else str(found)


def model_info(body: JsonValue) -> JsonValue:
    return {
        "model": lookup(body, ("model",)) or "unknown",
        "customLlmProvider": lookup(body, ("custom_llm_provider",)),
        "modelGroup": _metadata(body, "model_group"),
        "apiBase": lookup(body, ("api_base",)),
        "deployment": _metadata(body, "deployment"),
    }


def user_info(body: JsonValue) -> JsonValue:
    return {
        "endUser": lookup(body, ("user",)),
        "userApiKeyUserId": _metadata(body, "user_api_key_user_id"),
        "userApiKeyTeamId": _metadata(body, "user_api_key_team_id"),
        "userApiKeyEndUserId": _metadata(body, "user_api_key_end_user_id"),
        "userApiKeyAlias": _metadata(body, "user_api_key_alias"),
    }


def _content_list(message: JsonValue) -> tuple[JsonValue, ...]:
    content: Final = lookup(message, ("content",))
    return tuple(content) if isinstance(content, list) else ()


def _content_parts(messages: JsonValue) -> Iterator[JsonValue]:
    if not isinstance(messages, list):
        return
    for message in messages:
        yield from _content_list(message)


def has_images(messages: JsonValue) -> bool:
    return any(lookup(part, ("type",)) in ("image_url", "image") for part in _content_parts(messages))


def usage(response: JsonValue) -> JsonValue:
    found: Final = lookup(response, ("usage",))
    if not isinstance(found, dict):
        return {}
    return {
        "promptTokens": found.get("prompt_tokens", 0),
        "completionTokens": found.get("completion_tokens", 0),
        "totalTokens": found.get("total_tokens", 0),
        "promptTokensDetails": found.get("prompt_tokens_details"),
        "completionTokensDetails": found.get("completion_tokens_details"),
    }


def is_sampled(request_id: str | None, sample_rate: float) -> bool:
    """Decided per request rather than per event, so a request's entries are kept or dropped together."""
    if sample_rate >= 1.0:
        return True
    digest: Final = hashlib.sha256((request_id or "").encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < sample_rate


def log_line(
    severity: Severity, message: str, log_type: str, timestamp: datetime, fields: Mapping[str, JsonValue]
) -> str:
    return json.dumps(
        {
            "severity": severity.name,
            "message": message,
            "timestamp": timestamp.isoformat(),
            "logType": log_type,
            "component": "litellm",
            **fields,
        }
    )


def _request_id(source: Mapping[str, object]) -> str | None:
    found: Final = source.get("litellm_call_id")
    return found if isinstance(found, str) else None


def _duration_ms(start_time: object, end_time: object) -> float | None:
    if not isinstance(start_time, datetime) or not isinstance(end_time, datetime):
        return None
    return round((end_time - start_time).total_seconds() * 1000, 2)


def _error(exception: object) -> JsonValue:
    return {
        "message": str(exception),
        "type": type(exception).__name__,
        "traceback": "".join(traceback.format_tb(exception.__traceback__))
        if isinstance(exception, BaseException)
        else None,
    }


class GCPLogsStdoutLogger(CustomLogger):
    def __init__(self, settings: GCPStdoutLoggerSettings) -> None:
        super().__init__()
        self.settings: Final = settings
        verbose_proxy_logger.info("GCPLogsStdoutLogger initialized: %s", settings)

    def _log(
        self,
        severity: Severity,
        message: str,
        log_type: str,
        request_id: str | None,
        fields: Callable[[], Mapping[str, JsonValue]],
    ) -> None:
        if not self.settings.enabled or severity < self.settings.min_severity:
            return
        if not is_sampled(request_id, self.settings.sample_rate):
            return
        try:
            line: Final = log_line(severity, message, log_type, datetime.now(timezone.utc), fields())
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        except Exception as e:  # noqa: BLE001  # a logging sink must never fail or reject the request it observes
            verbose_proxy_logger.error("GCPLogsStdoutLogger: failed to write %s: %s", log_type, e)

    async def async_pre_call_hook(
        self,
        user_api_key_dict: object,
        cache: object,
        data: Mapping[str, object],
        call_type: str,
    ) -> None:
        def fields() -> Mapping[str, JsonValue]:
            request: Final = json_body(data)
            model: Final = lookup(request, ("model",)) or "unknown"
            return {
                "providerRequest": request,
                "modelInfo": model_info(request),
                "userInfo": user_info(request),
                "requestId": _request_id(data),
                "sessionId": session_id(request),
                "callType": call_type,
                "headers": lookup(request, ("headers",)) if self.settings.include_headers else None,
                "apiBase": lookup(request, ("api_base",)),
                "labels": {
                    "eventType": "provider_request_sent",
                    "model": model,
                    "hasImages": has_images(lookup(request, ("messages",))),
                    "callType": call_type,
                },
            }

        self._log(
            Severity.INFO,
            f"LiteLLM sending request to provider: {data.get('model', 'unknown')}",
            "provider_request_sent",
            _request_id(data),
            fields,
        )

    async def async_post_call_success_hook(
        self,
        data: Mapping[str, object],
        user_api_key_dict: object,
        response: object,
    ) -> None:
        def fields() -> Mapping[str, JsonValue]:
            request: Final = json_body(data)
            body: Final = json_body(response)
            call_type: Final = lookup(request, ("call_type",)) or "completion"
            return {
                "providerResponse": body,
                "modelInfo": model_info(request),
                "userInfo": user_info(request),
                "usage": usage(body),
                "requestId": _request_id(data),
                "sessionId": session_id(request),
                "callType": call_type,
                "labels": {
                    "eventType": "provider_response_received",
                    "model": lookup(request, ("model",)) or "unknown",
                    "hasImages": has_images(lookup(request, ("messages",))),
                    "callType": call_type,
                },
            }

        self._log(
            Severity.INFO,
            f"LiteLLM received response from provider: {data.get('model', 'unknown')}",
            "provider_response_received",
            _request_id(data),
            fields,
        )

    def _completion_fields(
        self, kwargs: Mapping[str, object], response_obj: object, event: str, start_time: object, end_time: object
    ) -> Mapping[str, JsonValue]:
        request: Final = json_body(kwargs)
        body: Final = json_body(response_obj)
        performance: Final[JsonValue] = (
            {"durationMs": _duration_ms(start_time, end_time), "cached": kwargs.get("cache_hit") is True}
            if event == "request_success"
            else {"durationMs": _duration_ms(start_time, end_time)}
        )
        return {
            "request": request,
            "response": body,
            "modelInfo": model_info(request),
            "userInfo": user_info(request),
            "performance": performance,
            "usage": usage(body),
            "requestId": _request_id(kwargs),
            "sessionId": session_id(request),
            "labels": {
                "eventType": event,
                "model": lookup(request, ("model",)) or "unknown",
                "hasImages": has_images(lookup(request, ("messages",))),
            },
        }

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._log(
            Severity.INFO,
            f"LiteLLM request completed successfully: {kwargs.get('model', 'unknown')}",
            "request_success",
            _request_id(kwargs),
            lambda: self._completion_fields(kwargs, response_obj, "request_success", start_time, end_time),
        )

    async def async_log_stream_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._log(
            Severity.INFO,
            f"LiteLLM streaming request completed: {kwargs.get('model', 'unknown')}",
            "stream_complete",
            _request_id(kwargs),
            lambda: self._completion_fields(kwargs, response_obj, "stream_complete", start_time, end_time),
        )

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        def fields() -> Mapping[str, JsonValue]:
            request: Final = json_body(kwargs)
            return {
                "request": request,
                "error": _error(response_obj),
                "modelInfo": model_info(request),
                "userInfo": user_info(request),
                "performance": {"durationMs": _duration_ms(start_time, end_time)},
                "requestId": _request_id(kwargs),
                "sessionId": session_id(request),
                "labels": {
                    "eventType": "request_failure",
                    "model": lookup(request, ("model",)) or "unknown",
                    "hasImages": has_images(lookup(request, ("messages",))),
                    "errorType": type(response_obj).__name__,
                },
            }

        self._log(
            Severity.ERROR,
            f"LiteLLM request failed: {response_obj}",
            "request_failure",
            _request_id(kwargs),
            fields,
        )


gcp_logger: Final = GCPLogsStdoutLogger(GCPStdoutLoggerSettings.from_env(os.environ))
