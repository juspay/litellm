"""
Production Logger with GCS Support for LiteLLM Proxy Server
Logs to separate GCS buckets for success/error events with custom folder structures
"""

import json
import os
import re
import time
import uuid
from datetime import datetime
from typing import Optional

import anyio
import anyio.to_process

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.gcs_bucket.gcs_bucket_base import GCSBucketBase
from litellm.integrations.gcs_bucket.log_encryption import (
    encrypt_log_payload,
    encrypted_object_name,
    try_load_encryption_config_from_env,
)
from litellm._logging import _redact_string
from litellm.integrations.gcs_bucket.redaction import (
    REDACT_ENABLED,
    redact_messages,
    redact_text,
)

_GCS_PREPARATION_LIMITER = anyio.CapacityLimiter(1)
_GCS_REDACTION_PROCESS_LIMITER = anyio.CapacityLimiter(1)
_GCS_SANITIZATION_THREAD_LIMITER = anyio.CapacityLimiter(1)


def _sanitize_for_json(obj, seen=None):
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return None
    seen.add(id(obj))
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v, seen) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(item, seen) for item in obj]
    if isinstance(obj, tuple):
        return [_sanitize_for_json(item, seen) for item in obj]
    if hasattr(obj, "model_dump"):
        try:
            return _sanitize_for_json(obj.model_dump(), seen)
        except Exception:
            return str(obj)
    return str(obj)


def _gcs_filename_user_part(email) -> str:
    if not email:
        return "unknown"
    local_part = str(email).split("@", 1)[0]
    sanitized = re.sub(r"[^A-Za-z0-9]+", "_", local_part).strip("_")
    return sanitized or "unknown"


def _sanitize_before_building_log(obj):
    if REDACT_ENABLED:
        return obj
    return _sanitize_for_json(obj)


def _redact_and_serialize_log(value, log_type):
    if log_type == "success":
        conversation = value.get("conversation")
        if isinstance(conversation, dict):
            conversation["messages"] = redact_messages(conversation.get("messages"))

        response = value.get("response")
        if isinstance(response, dict):
            if "content" in response:
                response["content"] = redact_text(response["content"])
            if "reasoning_content" in response:
                response["reasoning_content"] = redact_text(response["reasoning_content"])
            thinking_blocks = response.get("thinking_blocks")
            if isinstance(thinking_blocks, list):
                for block in thinking_blocks:
                    if isinstance(block, dict) and "thinking" in block:
                        block["thinking"] = redact_text(block["thinking"])
    else:
        request = value.get("request")
        if isinstance(request, dict):
            request["first_message"] = json.dumps(redact_messages(request.get("first_message")), default=str)

    return json.dumps(value, default=str)


async def _prepare_gcs_payload_async(value, log_type):
    async with _GCS_PREPARATION_LIMITER:
        sanitized = await anyio.to_thread.run_sync(
            _sanitize_for_json,
            value,
            abandon_on_cancel=True,
            limiter=_GCS_SANITIZATION_THREAD_LIMITER,
        )
        return await anyio.to_process.run_sync(
            _redact_and_serialize_log,
            sanitized,
            log_type,
            cancellable=True,
            limiter=_GCS_REDACTION_PROCESS_LIMITER,
        )


class ProductionGCSLogger(CustomLogger):
    """Production logger with async GCS bucket support using custom folder structures"""

    def __init__(self):
        super().__init__()
        self.success_bucket_name = os.getenv("GCS_SUCCESS_BUCKET_NAME")
        self.error_bucket_name = os.getenv("GCS_ERROR_BUCKET_NAME")
        self.service_account_path = os.getenv("GCS_PATH_SERVICE_ACCOUNT")

        # Initialize GCS base for async operations
        self.gcs_base = GCSBucketBase(bucket_name=self.success_bucket_name)

        self.encryption_config, self.encryption_config_error = try_load_encryption_config_from_env()
        if self.encryption_config is not None:
            verbose_logger.info("GCS log encryption enabled (client-side hybrid, KMS-wrapped key)")
        elif self.encryption_config_error is not None:
            verbose_logger.error(
                f"GCS log encryption misconfigured; uploads will be skipped: {self.encryption_config_error}"
            )

        if not self.success_bucket_name or not self.error_bucket_name:
            verbose_logger.warning("⚠️  GCS bucket names not set. GCS logging disabled.")
        else:
            verbose_logger.info(f"✅ GCS initialized: {self.success_bucket_name}, {self.error_bucket_name}")

    async def _upload_to_gcs_async(self, data: dict, bucket_name: str, log_type: str):
        """Upload log data to GCS bucket using async I/O"""
        if not bucket_name:
            return

        try:
            if self.encryption_config_error is not None:
                verbose_logger.error(
                    f"GCS log encryption misconfigured; refusing to write plaintext logs: {self.encryption_config_error}"
                )
                return

            timestamp = datetime.utcnow().strftime("%H-%M-%S")
            date = datetime.utcnow().strftime("%Y-%m-%d")
            correlation_id = data.get("correlation_id", str(uuid.uuid4()))
            user_part = _gcs_filename_user_part((data.get("user") or {}).get("email"))

            if log_type == "success":
                # Success logs: date={date}/{timestamp}_{user}_{correlation_id}.json
                # Using hive-style partitioning for BigQuery cost optimization
                # User/dept/team info is in JSON for querying
                filename = f"{timestamp}_{user_part}_{correlation_id}.json"
                gcs_path = f"success/date={date}/{filename}"
            else:
                # Error logs: date={date}/{timestamp}_{user}_{correlation_id}.json
                # Using hive-style partitioning for BigQuery cost optimization
                filename = f"{timestamp}_{user_part}_{correlation_id}.json"
                gcs_path = f"failure/date={date}/{filename}"

            if REDACT_ENABLED:
                json_data = await _prepare_gcs_payload_async(data, log_type)
            else:
                json_data = json.dumps(data, default=str)

            upload_payload = json_data
            upload_object_name = gcs_path
            if self.encryption_config is not None:
                envelope_metadata = {
                    "log_type": log_type,
                    "correlation_id": str(correlation_id),
                    "date": date,
                    "timestamp": timestamp,
                    "user": user_part,
                }
                upload_payload = encrypt_log_payload(
                    json_data, self.encryption_config, object_name=gcs_path, metadata=envelope_metadata
                )
                upload_object_name = encrypted_object_name(gcs_path)

            headers = await self.gcs_base.construct_request_headers(
                service_account_json=self.service_account_path, vertex_instance=None
            )
            await self.gcs_base._log_json_data_on_gcs(
                headers=headers,
                bucket_name=bucket_name,
                object_name=upload_object_name,
                logging_payload=upload_payload,
            )

        except Exception as e:
            verbose_logger.exception(f"❌ GCS upload error: {e}")

    def log_pre_api_call(self, model, messages, kwargs):
        pass

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        pass

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        pass

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        pass

    def _get_session_id(self, kwargs, litellm_params, metadata) -> Optional[str]:
        """
        Extract session ID from request parameters.
        Priority: litellm_session_id > metadata.session_id
        """
        if litellm_params.get("litellm_session_id"):
            return str(litellm_params.get("litellm_session_id"))
        if metadata.get("session_id"):
            return str(metadata.get("session_id"))
        if kwargs.get("litellm_session_id"):
            return str(kwargs.get("litellm_session_id"))
        return None

    def _should_skip_logging(self, kwargs) -> bool:
        """
        Check if logging should be skipped based on x-litellm-disable-logging header.

        Returns True if header is present and set to "true" (case-insensitive).
        """
        try:
            from litellm.litellm_core_utils.llm_request_utils import (
                get_proxy_server_request_headers,
            )

            litellm_params = kwargs.get("litellm_params", {})
            request_headers = get_proxy_server_request_headers(litellm_params)

            disable_logging_header = request_headers.get("x-litellm-disable-logging", "")

            # Check if header value is "true" (case-insensitive)
            if disable_logging_header.lower().strip() == "true":
                verbose_logger.debug("GCS Logger: Skipping logging due to x-litellm-disable-logging header")
                return True

            return False
        except Exception as e:
            # Don't fail logging if header check fails
            verbose_logger.debug(f"GCS Logger: Error checking disable-logging header: {e}")
            return False

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        """Log successful requests for LLM training history"""
        # Check if logging should be skipped via header
        if self._should_skip_logging(kwargs):
            return

        try:
            correlation_id = getattr(response_obj, "id", None) or str(uuid.uuid4())
            litellm_params = kwargs.get("litellm_params", {})
            metadata = litellm_params.get("metadata", litellm_params.get("litellm_metadata", {})) or litellm_params.get(
                "litellm_metadata", {}
            )
            session_id = self._get_session_id(kwargs, litellm_params, metadata)

            success_log = {
                "correlation_id": correlation_id,
                "timestamp": time.time(),
                "timestamp_iso": datetime.utcnow().isoformat(),
                "litellm_session_id": session_id,
                "type": "SUCCESS",
                "user": {
                    "email": (
                        metadata.get("user_api_key_user_email")
                        or metadata.get("user_email")
                        or kwargs.get("user_email")
                        or kwargs.get("metadata", {}).get("user_api_key_user_email")
                    ),
                    "user_id": metadata.get("user_api_key_user_id"),
                    "team_alias": metadata.get("user_api_key_team_alias"),
                    "department": (metadata.get("user_api_key_metadata") or {}).get("department", "unknown"),
                },
                "model": {
                    "requested": kwargs.get("model"),
                    "used": getattr(response_obj, "model", None),
                    "deployment": metadata.get("deployment"),
                    "model_group": metadata.get("model_group"),
                    "mode": metadata.get("model_info", {}).get("mode"),
                },
                "conversation": {
                    "messages": kwargs.get("input", kwargs.get("messages", [])),
                    "temperature": kwargs.get("temperature"),
                    "max_tokens": kwargs.get("max_tokens"),
                    "top_p": kwargs.get("top_p"),
                    "frequency_penalty": kwargs.get("frequency_penalty"),
                    "presence_penalty": kwargs.get("presence_penalty"),
                    "tools": kwargs.get("tools"),
                    "tool_choice": kwargs.get("tool_choice"),
                },
                "response": {},
                "usage": {},
                "cost": 0,
                "timing": {
                    "start_time": str(start_time),
                    "end_time": str(end_time),
                    "duration_seconds": ((end_time - start_time).total_seconds() if start_time and end_time else None),
                    "llm_api_duration_ms": metadata.get("llm_api_duration_ms"),
                },
                "headers": metadata.get("headers"),
            }
            if hasattr(response_obj, "choices") and response_obj.choices:
                choice = response_obj.choices[0]
                success_log["response"] = {
                    "finish_reason": getattr(choice, "finish_reason", None),
                    "content": None,
                    "tool_calls": None,
                    "function_call": None,
                    "reasoning_content": None,
                    "thinking_blocks": None,
                    "reasoning_items": None,
                }

                if hasattr(choice, "message"):
                    message = choice.message
                    success_log["response"]["content"] = getattr(message, "content", None)
                    reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
                    success_log["response"]["reasoning_content"] = reasoning
                    success_log["response"]["tool_calls"] = _sanitize_before_building_log(
                        getattr(message, "tool_calls", None)
                    )
                    success_log["response"]["function_call"] = _sanitize_before_building_log(
                        getattr(message, "function_call", None)
                    )
                    thinking_blocks = _sanitize_before_building_log(getattr(message, "thinking_blocks", None))
                    success_log["response"]["thinking_blocks"] = thinking_blocks
                    success_log["response"]["reasoning_items"] = _sanitize_before_building_log(
                        getattr(message, "reasoning_items", None)
                    )

                # --- RL training fields: logprobs + token_ids ---
                if hasattr(choice, "logprobs") and choice.logprobs is not None:
                    try:
                        if hasattr(choice.logprobs, "model_dump"):
                            success_log["response"]["logprobs"] = choice.logprobs.model_dump()
                        elif hasattr(choice.logprobs, "to_dict"):
                            success_log["response"]["logprobs"] = choice.logprobs.to_dict()
                        else:
                            success_log["response"]["logprobs"] = choice.logprobs
                    except Exception:
                        success_log["response"]["logprobs"] = str(choice.logprobs)

                token_ids = getattr(choice, "token_ids", None)
                if token_ids is None:
                    provider_fields = getattr(choice, "provider_specific_fields", {}) or {}
                    token_ids = provider_fields.get("token_ids")
                if token_ids is not None:
                    success_log["response"]["token_ids"] = token_ids

                provider_fields = getattr(choice, "provider_specific_fields", {}) or {}
                if provider_fields:
                    success_log["response"]["provider_specific_fields"] = provider_fields

            if hasattr(response_obj, "prompt_token_ids"):
                success_log["prompt_token_ids"] = response_obj.prompt_token_ids
            if hasattr(response_obj, "usage"):
                usage = response_obj.usage
                success_log["usage"] = {
                    "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(usage, "completion_tokens", 0),
                    "total_tokens": getattr(usage, "total_tokens", 0),
                }

            try:
                success_log["cost"] = litellm.completion_cost(completion_response=response_obj)
            except Exception:
                success_log["cost"] = 0

            if self.success_bucket_name:
                await self._upload_to_gcs_async(success_log, self.success_bucket_name, "success")

        except Exception as e:
            verbose_logger.exception(f"Error logging success: {e}")

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        """Log failed requests for debugging"""
        # Check if logging should be skipped via header
        if self._should_skip_logging(kwargs):
            return

        try:
            correlation_id = getattr(response_obj, "id", None) or str(uuid.uuid4())
            litellm_params = kwargs.get("litellm_params", {})
            metadata = litellm_params.get("metadata", litellm_params.get("litellm_metadata", {})) or litellm_params.get(
                "litellm_metadata", {}
            )
            session_id = self._get_session_id(kwargs, litellm_params, metadata)

            error_log = {
                "correlation_id": correlation_id,
                "timestamp": time.time(),
                "timestamp_iso": datetime.utcnow().isoformat(),
                "litellm_session_id": session_id,
                "type": "ERROR",
                "user": {
                    "email": metadata.get("user_api_key_user_email"),
                    "user_id": metadata.get("user_api_key_user_id"),
                    "team_alias": metadata.get("user_api_key_team_alias"),
                    "department": (metadata.get("user_api_key_metadata") or {}).get("department"),
                },
                "model": {
                    "requested": kwargs.get("model"),
                    "deployment": metadata.get("deployment"),
                    "model_group": metadata.get("model_group"),
                    "api_base": _redact_string(str(litellm_params.get("api_base") or "")) or None,
                    "provider": litellm_params.get("custom_llm_provider"),
                },
                "request": {
                    "messages_count": len(kwargs.get("messages", [])),
                    "first_message": (
                        kwargs.get("messages", [])
                        if REDACT_ENABLED
                        else _redact_string(json.dumps(kwargs.get("messages", []), default=str))
                    ),
                    "max_tokens": kwargs.get("max_tokens"),
                    "route": metadata.get("user_api_key_request_route"),
                },
                "error": {
                    "type": type(response_obj).__name__,
                    "message": _redact_string(str(response_obj)),
                    "exception": _redact_string(str(kwargs.get("exception", ""))),
                    "traceback": _redact_string(str(kwargs.get("traceback_exception", ""))),
                },
                "timing": {
                    "start_time": str(start_time),
                    "end_time": str(end_time),
                    "duration_seconds": ((end_time - start_time).total_seconds() if start_time and end_time else None),
                    "llm_api_duration_ms": metadata.get("llm_api_duration_ms"),
                },
            }

            if self.error_bucket_name:
                await self._upload_to_gcs_async(error_log, self.error_bucket_name, "error")

        except Exception as e:
            verbose_logger.exception(f"Error logging failure: {e}")


logger_instance = ProductionGCSLogger()
