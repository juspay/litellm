"""Request and response archive for the proxy.

Writes one JSON object per request into a success bucket or a failure bucket.
Object names are hive partitioned by date so BigQuery can load them as
newline-delimited JSON with a `date` partition column.
"""

import json
import os
import re
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final, NotRequired, Protocol, runtime_checkable

import anyio.to_thread
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import redact_string, verbose_logger
from litellm._uuid import uuid
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.gcs_bucket.gcs_bucket_base import GCSBucketBase
from litellm.integrations.gcs_bucket.log_encryption import (
    LogEncryptionConfig,
    encrypt_log_payload,
    encrypted_object_name,
    try_load_encryption_config_from_env,
)
from litellm.integrations.gcs_bucket.redaction import redact_payload
from litellm.litellm_core_utils.attribute_shapes import has_attributes
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, attribute_or_none, length_of

_EMPTY: Final[Mapping[str, object]] = {}
_DISABLE_LOGGING_HEADER: Final = "x-litellm-disable-logging"


@runtime_checkable
class _HasModelDump(Protocol):
    def model_dump(self) -> object: ...


@runtime_checkable
class _HasToDict(Protocol):
    def to_dict(self) -> object: ...


class _HasPromptTokenIds(Protocol):
    prompt_token_ids: object


class UserBlock(TypedDict):
    email: ReadOnly[object]
    user_id: ReadOnly[object]
    team_alias: ReadOnly[object]
    department: ReadOnly[object]


class TimingBlock(TypedDict):
    start_time: ReadOnly[str]
    end_time: ReadOnly[str]
    duration_seconds: ReadOnly[float | None]
    llm_api_duration_ms: ReadOnly[object]


class RequestBlock(TypedDict):
    messages_count: ReadOnly[int]
    first_message: ReadOnly[str]
    max_tokens: ReadOnly[object]
    route: ReadOnly[object]


class ErrorBlock(TypedDict):
    type: ReadOnly[str]
    message: ReadOnly[str]
    exception: ReadOnly[str]
    traceback: ReadOnly[str]


class SuccessPayload(TypedDict):
    correlation_id: ReadOnly[str]
    timestamp: ReadOnly[float]
    timestamp_iso: ReadOnly[str]
    litellm_session_id: ReadOnly[str | None]
    type: ReadOnly[str]
    user: ReadOnly[UserBlock]
    model: ReadOnly[Mapping[str, object]]
    conversation: ReadOnly[Mapping[str, object]]
    response: ReadOnly[Mapping[str, object]]
    usage: ReadOnly[Mapping[str, object]]
    cost: ReadOnly[object]
    timing: ReadOnly[TimingBlock]
    headers: ReadOnly[object]
    prompt_token_ids: NotRequired[ReadOnly[object]]


class ErrorPayload(TypedDict):
    correlation_id: ReadOnly[str]
    timestamp: ReadOnly[float]
    timestamp_iso: ReadOnly[str]
    litellm_session_id: ReadOnly[str | None]
    type: ReadOnly[str]
    user: ReadOnly[UserBlock]
    model: ReadOnly[Mapping[str, object]]
    request: ReadOnly[RequestBlock]
    error: ReadOnly[ErrorBlock]
    timing: ReadOnly[TimingBlock]


def _duration_seconds(start_time: object, end_time: object) -> float | None:
    if isinstance(start_time, datetime) and isinstance(end_time, datetime):
        return (end_time - start_time).total_seconds()
    if isinstance(start_time, (int, float)) and isinstance(end_time, (int, float)):
        return float(end_time) - float(start_time)
    return None


def _session_id(
    kwargs: Mapping[str, object],
    litellm_params: Mapping[str, object],
    metadata: Mapping[str, object],
) -> str | None:
    candidates: Final = (
        litellm_params.get("litellm_session_id"),
        metadata.get("session_id"),
        kwargs.get("litellm_session_id"),
    )
    return next((str(candidate) for candidate in candidates if candidate), None)


def _department(
    metadata: Mapping[str, object],
    litellm_metadata: Mapping[str, object],
    default: str | None,
) -> object:
    user_metadata: Final = (
        as_str_mapping(metadata.get("user_api_key_metadata"))
        or as_str_mapping(litellm_metadata.get("user_api_key_metadata"))
    )
    if user_metadata is None:
        return default
    return user_metadata.get("department", default)


def _resolved_email(
    kwargs: Mapping[str, object],
    metadata: Mapping[str, object],
    litellm_metadata: Mapping[str, object],
) -> object:
    kwargs_metadata: Final = as_str_mapping(kwargs.get("metadata")) or _EMPTY
    return (
        metadata.get("user_api_key_user_email")
        or metadata.get("user_email")
        or litellm_metadata.get("user_api_key_user_email")
        or litellm_metadata.get("user_email")
        or kwargs.get("user_email")
        or kwargs_metadata.get("user_api_key_user_email")
    )


def _user_block(
    kwargs: Mapping[str, object],
    metadata: Mapping[str, object],
    litellm_metadata: Mapping[str, object],
    default_department: str | None,
) -> UserBlock:
    return {
        "email": _resolved_email(kwargs, metadata, litellm_metadata),
        "user_id": metadata.get("user_api_key_user_id") or litellm_metadata.get("user_api_key_user_id"),
        "team_alias": metadata.get("user_api_key_team_alias") or litellm_metadata.get("user_api_key_team_alias"),
        "department": _department(metadata, litellm_metadata, default_department),
    }


def _timing_block(start_time: object, end_time: object, metadata: Mapping[str, object]) -> TimingBlock:
    return {
        "start_time": str(start_time),
        "end_time": str(end_time),
        "duration_seconds": _duration_seconds(start_time, end_time),
        "llm_api_duration_ms": metadata.get("llm_api_duration_ms"),
    }


def _usage_block(response_obj: object) -> Mapping[str, object]:
    usage: Final = attribute_or_none(response_obj, "usage")
    if usage is None:
        return _EMPTY
    return {
        "prompt_tokens": attribute_or_none(usage, "prompt_tokens"),
        "completion_tokens": attribute_or_none(usage, "completion_tokens"),
        "total_tokens": attribute_or_none(usage, "total_tokens"),
    }


def _following_choice(response_obj: object) -> object | None:
    return next(iter(as_object_list(attribute_or_none(response_obj, "choices")) or ()), None)


def _serialize_logprobs(logprobs: object) -> object:
    try:
        return _serialized_logprobs(logprobs)
    except Exception:  # noqa: BLE001  # provider logprobs implementations vary; fall back to str
        return str(logprobs)


def _serialized_logprobs(logprobs: object) -> object:
    if isinstance(logprobs, _HasModelDump):
        return logprobs.model_dump()
    if isinstance(logprobs, _HasToDict):
        return logprobs.to_dict()
    return logprobs


def _response_block(response_obj: object) -> Mapping[str, object]:
    choice: Final = _following_choice(response_obj)
    if choice is None:
        return _EMPTY
    message: Final = attribute_or_none(choice, "message")
    response: Final[dict[str, object]] = {
        "finish_reason": attribute_or_none(choice, "finish_reason"),
        "content": attribute_or_none(message, "content"),
        "tool_calls": attribute_or_none(message, "tool_calls"),
        "function_call": attribute_or_none(message, "function_call"),
        "reasoning_content": attribute_or_none(message, "reasoning_content"),
    }
    raw_logprobs: Final = attribute_or_none(choice, "logprobs")
    if raw_logprobs is not None:
        response["logprobs"] = _serialize_logprobs(raw_logprobs)

    provider_fields: Final = as_str_mapping(attribute_or_none(choice, "provider_specific_fields"))
    direct_token_ids: Final = attribute_or_none(choice, "token_ids")
    token_ids: Final = (
        direct_token_ids
        if direct_token_ids is not None
        else (provider_fields.get("token_ids") if provider_fields is not None else None)
    )
    if token_ids is not None:
        response["token_ids"] = token_ids
    if provider_fields:
        response["provider_specific_fields"] = provider_fields
    return response


def _cost_of(response_obj: object) -> object:
    try:
        return litellm.completion_cost(completion_response=response_obj)
    except Exception as e:  # noqa: BLE001  # pricing raises provider-specific errors, none may break the log
        verbose_logger.debug("GCS logger could not price the response: %s", e)
        return 0


def _request_messages(kwargs: Mapping[str, object]) -> object:
    return kwargs.get("input") or kwargs.get("messages") or ()


def _conversation_block(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "messages": _request_messages(kwargs),
        "temperature": kwargs.get("temperature"),
        "max_tokens": kwargs.get("max_tokens"),
        "top_p": kwargs.get("top_p"),
        "frequency_penalty": kwargs.get("frequency_penalty"),
        "presence_penalty": kwargs.get("presence_penalty"),
        "tools": kwargs.get("tools"),
        "tool_choice": kwargs.get("tool_choice"),
    }


def should_skip_logging(kwargs: Mapping[str, object]) -> bool:
    """Return True when the caller asked to suppress GCS logging via x-litellm-disable-logging."""
    litellm_params: Final = as_str_mapping(kwargs.get("litellm_params")) or _EMPTY
    request: Final = as_str_mapping(litellm_params.get("proxy_server_request")) or _EMPTY
    headers: Final = as_str_mapping(request.get("headers")) or _EMPTY
    skip: Final = any(
        header_name.lower() == _DISABLE_LOGGING_HEADER and _is_true(header_value)
        for header_name, header_value in headers.items()
    )
    if skip:
        verbose_logger.debug("GCS Logger: Skipping logging due to x-litellm-disable-logging header")
    return skip


def _is_true(header_value: object) -> bool:
    return isinstance(header_value, str) and header_value.strip().lower() == "true"


def _correlation_id(response_obj: object) -> str:
    return str(attribute_or_none(response_obj, "id") or uuid.uuid4())


def upload_object_name(log_type: str, correlation_id: str, now: datetime) -> str:
    return f"{log_type}/date={now.strftime('%Y-%m-%d')}/{now.strftime('%H-%M-%S')}_{correlation_id}.json"


def gcs_filename_user_part(email: object) -> str:
    """The user segment BigQuery and a human can read in an object name, derived from the log email."""
    if not email:
        return "unknown"
    local_part: Final = str(email).split("@", 1)[0]
    sanitized: Final = re.sub(r"[^A-Za-z0-9]+", "_", local_part).strip("_")
    return sanitized or "unknown"


def payload_user_part(payload: Mapping[str, object]) -> str:
    """The user segment BigQuery and a human can read in an object name, derived from the log email."""
    user: Final = as_str_mapping(payload.get("user")) or _EMPTY
    return gcs_filename_user_part(user.get("email"))


def envelope_metadata(payload: Mapping[str, object], log_type: str, now: datetime) -> Mapping[str, str]:
    return {
        "log_type": log_type,
        "correlation_id": str(payload.get("correlation_id") or ""),
        "date": now.strftime("%Y-%m-%d"),
        "timestamp": now.strftime("%H-%M-%S"),
        "user": payload_user_part(payload),
    }


def _resolved_metadata(litellm_params: Mapping[str, object]) -> tuple[Mapping[str, object], Mapping[str, object]]:
    litellm_metadata: Final = as_str_mapping(litellm_params.get("litellm_metadata")) or _EMPTY
    metadata: Final = as_str_mapping(litellm_params.get("metadata")) or litellm_metadata
    return metadata, litellm_metadata


def _prompt_token_ids_block(response_obj: object) -> Mapping[str, object]:
    if not has_attributes(response_obj, _HasPromptTokenIds, "prompt_token_ids"):
        return _EMPTY
    return {"prompt_token_ids": response_obj.prompt_token_ids}


def success_payload(
    kwargs: Mapping[str, object],
    response_obj: object,
    start_time: object,
    end_time: object,
    now: datetime,
) -> SuccessPayload:
    litellm_params: Final = as_str_mapping(kwargs.get("litellm_params")) or _EMPTY
    metadata, litellm_metadata = _resolved_metadata(litellm_params)
    return SuccessPayload(
        correlation_id=_correlation_id(response_obj),
        timestamp=time.time(),
        timestamp_iso=now.isoformat(),
        litellm_session_id=_session_id(kwargs, litellm_params, metadata),
        type="SUCCESS",
        user=_user_block(kwargs, metadata, litellm_metadata, default_department="unknown"),
        model={
            "requested": kwargs.get("model"),
            "used": attribute_or_none(response_obj, "model"),
            "deployment": metadata.get("deployment"),
            "model_group": metadata.get("model_group"),
            "mode": (as_str_mapping(metadata.get("model_info")) or _EMPTY).get("mode"),
        },
        conversation=_conversation_block(kwargs),
        response=_response_block(response_obj),
        usage=_usage_block(response_obj),
        cost=_cost_of(response_obj),
        timing=_timing_block(start_time, end_time, metadata),
        headers=metadata.get("headers"),
        **_prompt_token_ids_block(response_obj),
    )


def error_payload(
    kwargs: Mapping[str, object],
    response_obj: object,
    start_time: object,
    end_time: object,
    now: datetime,
) -> ErrorPayload:
    litellm_params: Final = as_str_mapping(kwargs.get("litellm_params")) or _EMPTY
    metadata, litellm_metadata = _resolved_metadata(litellm_params)
    return {
        "correlation_id": _correlation_id(response_obj),
        "timestamp": time.time(),
        "timestamp_iso": now.isoformat(),
        "litellm_session_id": _session_id(kwargs, litellm_params, metadata),
        "type": "ERROR",
        "user": _user_block(kwargs, metadata, litellm_metadata, default_department=None),
        "model": {
            "requested": kwargs.get("model"),
            "deployment": metadata.get("deployment"),
            "model_group": metadata.get("model_group"),
            "api_base": redact_string(str(litellm_params.get("api_base") or "")) or None,
            "provider": litellm_params.get("custom_llm_provider"),
        },
        "request": {
            "messages_count": length_of(as_object_list(_request_messages(kwargs)) or ()),
            "first_message": redact_string(json.dumps(_request_messages(kwargs), default=str)),
            "max_tokens": kwargs.get("max_tokens"),
            "route": metadata.get("user_api_key_request_route"),
        },
        "error": {
            "type": type(response_obj).__name__,
            "message": redact_string(str(response_obj)),
            "exception": redact_string(str(kwargs.get("exception", ""))),
            "traceback": redact_string(str(kwargs.get("traceback_exception", ""))),
        },
        "timing": _timing_block(start_time, end_time, metadata),
    }


def redacted_body(payload: Mapping[str, object]) -> str:
    """Serialize the payload for upload, redacting its strings first when redaction is on."""
    return json.dumps(redact_payload(payload), default=str)


class ProductionGCSLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.success_bucket_name = os.getenv("GCS_SUCCESS_BUCKET_NAME")
        self.error_bucket_name = os.getenv("GCS_ERROR_BUCKET_NAME")
        self.service_account_path = os.getenv("GCS_PATH_SERVICE_ACCOUNT")
        self.gcs_base = GCSBucketBase(bucket_name=self.success_bucket_name)
        self.encryption_config, self.encryption_config_error = try_load_encryption_config_from_env()
        if self.encryption_config is not None:
            verbose_logger.info("GCS log encryption is enabled, payloads are written as KMS-wrapped envelopes")
        elif self.encryption_config_error is not None:
            verbose_logger.error(
                "GCS log encryption is misconfigured, uploads are skipped rather than written in plaintext: %s",
                self.encryption_config_error,
            )
        if not self.success_bucket_name or not self.error_bucket_name:
            verbose_logger.warning("GCS bucket names are not set, GCS logging is disabled")
            return
        verbose_logger.info("GCS logging enabled for %s and %s", self.success_bucket_name, self.error_bucket_name)

    def _upload_target(self, payload: Mapping[str, object], log_type: str, now: datetime) -> "tuple[str, str] | None":
        """The object name and body to upload, or None when encryption is misconfigured.

        Fail closed: a half-configured key means a plaintext log would reach the bucket, so the upload is
        dropped instead.
        """
        if self.encryption_config_error is not None:
            verbose_logger.error(
                "GCS log encryption is misconfigured, refusing to write a plaintext log: %s",
                self.encryption_config_error,
            )
            return None
        user_part: Final = payload_user_part(payload)
        object_name: Final = upload_object_name(
            log_type=log_type,
            correlation_id=f"{user_part}_{payload.get('correlation_id') or uuid.uuid4()}",
            now=now,
        )
        body: Final = redacted_body(payload)
        encrypted: Final = self._encrypted_if_configured(body, payload, object_name, log_type, now)
        return (encrypted_object_name(object_name) if self.encryption_config is not None else object_name), encrypted

    def _encrypted_if_configured(
        self, body: str, payload: Mapping[str, object], object_name: str, log_type: str, now: datetime
    ) -> str:
        config: Final[LogEncryptionConfig | None] = self.encryption_config
        if config is None:
            return body
        return encrypt_log_payload(
            body,
            config,
            object_name=object_name,
            metadata=envelope_metadata(payload, log_type, now),
        )

    async def _upload(self, payload: Mapping[str, object], bucket_name: str, log_type: str, now: datetime) -> None:
        target: Final = await anyio.to_thread.run_sync(self._upload_target, payload, log_type, now)
        if target is None:
            return
        upload_name, body = target
        headers: Final = await self.gcs_base.construct_request_headers(
            service_account_json=self.service_account_path,
            vertex_instance=None,
        )
        await self.gcs_base._log_json_data_on_gcs(  # pyright: ignore[reportPrivateUsage]  # GCSBucketBase exposes no single-object upload
            headers=headers,
            bucket_name=bucket_name,
            object_name=upload_name,
            logging_payload=body,
        )

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        if not self.success_bucket_name or should_skip_logging(kwargs):
            return
        now: Final = datetime.now(timezone.utc)
        try:
            await self._upload(
                payload=success_payload(kwargs, response_obj, start_time, end_time, now),
                bucket_name=self.success_bucket_name,
                log_type="success",
                now=now,
            )
        except Exception as e:  # noqa: BLE001  # a logging callback must never fail the request it observes
            verbose_logger.exception("GCS success log upload failed: %s", e)

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        if not self.error_bucket_name or should_skip_logging(kwargs):
            return
        now: Final = datetime.now(timezone.utc)
        try:
            await self._upload(
                payload=error_payload(kwargs, response_obj, start_time, end_time, now),
                bucket_name=self.error_bucket_name,
                log_type="failure",
                now=now,
            )
        except Exception as e:  # noqa: BLE001  # a logging callback must never fail the request it observes
            verbose_logger.exception("GCS error log upload failed: %s", e)


logger_instance: Final = ProductionGCSLogger()
