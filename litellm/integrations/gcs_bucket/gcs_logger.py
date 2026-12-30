"""
Production Logger with GCS Support for LiteLLM Proxy Server
Logs to separate GCS buckets for success/error events with custom folder structures
"""

import asyncio
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

import anyio
import anyio.to_process

import litellm
from litellm._logging import verbose_logger
from litellm.cost_calculator import RealtimeAPITokenUsageProcessor
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.gcs_bucket.gcs_bucket_base import GCSBucketBase
from litellm.integrations.gcs_bucket.log_encryption import (
    encrypt_log_payload,
    encrypted_object_name,
    try_load_encryption_config_from_env,
)
from litellm.integrations.gcs_bucket.redaction import (
    REDACT_ENABLED,
    redact_messages,
    redact_text,
)
from litellm.types.utils import CallTypes, LiteLLMRealtimeStreamLoggingObject

_GCS_PREPARATION_LIMITER = anyio.CapacityLimiter(1)
_GCS_REDACTION_PROCESS_LIMITER = anyio.CapacityLimiter(1)
_GCS_SANITIZATION_THREAD_LIMITER = anyio.CapacityLimiter(1)
_REALTIME_TURN_UPLOAD_CONCURRENCY = 5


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


def _realtime_content_text(content: Any) -> str:
    """Extract final transcript/text from a realtime message content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return ""

    parts: List[str] = []
    for part in content:
        if isinstance(part, str):
            if part:
                parts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        transcript = part.get("transcript")
        text = part.get("text")
        part_text = transcript if isinstance(transcript, str) and transcript else text
        if isinstance(part_text, str) and part_text:
            parts.append(part_text)
    return "".join(parts)


def _realtime_message_text(item: Dict[str, Any]) -> str:
    if item.get("type") not in (None, "message"):
        return ""
    if item.get("role") not in (None, "user", "assistant", "system"):
        return ""
    text = _realtime_content_text(item.get("content"))
    if not text:
        transcript = item.get("transcript")
        if isinstance(transcript, str):
            text = transcript
    return text


def _get_realtime_session_info(results: Any) -> Tuple[Optional[str], Optional[str]]:
    """Get the session ID and backend model from realtime event results."""
    session_id: Optional[str] = None
    model: Optional[str] = None
    if not isinstance(results, list):
        return session_id, model

    for event in results:
        if not isinstance(event, dict):
            continue
        event_type = event.get("type")
        if event_type in ("session.created", "session.updated"):
            session = event.get("session")
            if not isinstance(session, dict):
                continue
            if session_id is None:
                raw_session_id = session.get("id")
                if raw_session_id:
                    session_id = str(raw_session_id)
            if model is None:
                raw_model = session.get("model")
                if raw_model:
                    model = str(raw_model)
        elif event_type == "response.done":
            response = event.get("response")
            if not isinstance(response, dict):
                continue
            if session_id is None:
                x_juspay = response.get("x_juspay")
                if isinstance(x_juspay, dict):
                    raw_session_id = x_juspay.get("session_id")
                    if raw_session_id:
                        session_id = str(raw_session_id)
            if model is None:
                raw_model = response.get("model")
                if raw_model:
                    model = str(raw_model)
    return session_id, model


LogKind = Literal[
    "realtime_turn",
    "realtime_session",
    "chat_completion",
    "other",
    "error",
]

_CHAT_COMPLETION_CALL_TYPES = frozenset(
    {
        CallTypes.completion.value,
        CallTypes.acompletion.value,
    }
)


def _get_call_type(kwargs: Dict[str, Any]) -> Optional[str]:
    call_type = kwargs.get("call_type")
    if call_type:
        return str(call_type)
    standard_logging_object = kwargs.get("standard_logging_object")
    if isinstance(standard_logging_object, dict):
        call_type = standard_logging_object.get("call_type")
        if call_type:
            return str(call_type)
    return None


def _get_success_log_kind(
    call_type: Optional[str], *, is_realtime: bool, is_turn: bool = False
) -> LogKind:
    if is_realtime:
        return "realtime_turn" if is_turn else "realtime_session"
    if call_type in _CHAT_COMPLETION_CALL_TYPES:
        return "chat_completion"
    return "other"


def _build_realtime_turn_response(turn: Dict[str, Any]) -> Dict[str, Any]:
    """Build the response object for a per-turn realtime log.

    Completed turns keep their final assistant response fields, but
    ``response.content`` becomes an ordered U/A transcript of the turn's user
    messages followed by the final assistant response. Intermediate assistant
    tool-call messages and tool outputs remain only in ``conversation.messages``.
    Incomplete turns keep ``response`` empty.
    """
    raw_response = turn.get("response")
    response = dict(raw_response) if isinstance(raw_response, dict) else {}
    if not turn.get("turn_complete"):
        return response

    content_parts: List[str] = []
    for message in turn.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        user_text = _realtime_content_text(message.get("content"))
        if user_text:
            content_parts.append(f"U: {user_text}")

    content_parts.append(f"A: {_realtime_content_text(response.get('content'))}")
    response["content"] = "\n".join(content_parts)
    return response


def _build_realtime_session_transcript(
    results: Any, fallback_messages: Any
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Build one chat-shaped session transcript from realtime events.

    Returns:
        conversation.messages: all system/user/prior-assistant messages in order,
            excluding the final assistant message.
        response: the final assistant message, in the same shape as a chat
            completion response. Empty when the session has no assistant text.
    """
    fallback = fallback_messages if isinstance(fallback_messages, list) else []
    system_messages: List[Dict[str, str]] = []
    seen_system: set[str] = set()
    fallback_user_texts: List[str] = []

    for message in fallback:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        text = _realtime_content_text(message.get("content"))
        if not text:
            continue
        if role == "system":
            if text not in seen_system:
                seen_system.add(text)
                system_messages.append({"role": "system", "content": text})
        elif role == "user":
            fallback_user_texts.append(text)

    entries: List[Dict[str, Any]] = []
    entries_by_id: Dict[str, Dict[str, Any]] = {}
    saw_user_transcription_event = False

    def upsert(item_id: Any, role: Any, text: str, status: Any = None) -> None:
        if role not in ("user", "assistant", "system"):
            return
        key = str(item_id) if item_id is not None else None
        if key is not None and key in entries_by_id:
            entry = entries_by_id[key]
            if text:
                entry["text"] = text
            if status:
                entry["status"] = status
            return
        if not text and key is None:
            return
        entry: Dict[str, Any] = {"role": role, "text": text, "status": status}
        if key is not None:
            entry["id"] = key
            entries_by_id[key] = entry
        entries.append(entry)

    if isinstance(results, list):
        for event in results:
            if not isinstance(event, dict):
                continue
            event_type = event.get("type")
            if event_type in ("conversation.item.added", "conversation.item.done"):
                item = event.get("item")
                if not isinstance(item, dict):
                    continue
                upsert(
                    item.get("id"),
                    item.get("role"),
                    _realtime_message_text(item),
                )
            elif event_type == "conversation.item.input_audio_transcription.completed":
                transcript = event.get("transcript")
                if isinstance(transcript, str) and transcript:
                    saw_user_transcription_event = True
                    upsert(event.get("item_id"), "user", transcript)
            elif event_type == "response.done":
                response = event.get("response")
                if not isinstance(response, dict):
                    continue
                status = response.get("status")
                output = response.get("output")
                if not isinstance(output, list):
                    continue
                for item in output:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") not in (None, "message"):
                        continue
                    upsert(
                        item.get("id"),
                        item.get("role") or "assistant",
                        _realtime_message_text(item),
                        status,
                    )

    # Use the already-collected user transcript list only when no ordered user
    # transcript events were retained (for example a custom event list that omits
    # them). Mixing the two could assign a transcript to the wrong user item after
    # a cancelled/barged-in turn.
    if not saw_user_transcription_event:
        fallback_user_index = 0
        for entry in entries:
            if entry["role"] != "user":
                continue
            fallback_text = (
                fallback_user_texts[fallback_user_index]
                if fallback_user_index < len(fallback_user_texts)
                else ""
            )
            fallback_user_index += 1
            if not entry["text"] and fallback_text:
                entry["text"] = fallback_text

    conversation_entries = [entry for entry in entries if entry.get("text")]
    assistant_indices = [
        index
        for index, entry in enumerate(conversation_entries)
        if entry["role"] == "assistant"
    ]
    if not assistant_indices:
        messages = system_messages + [
            {"role": entry["role"], "content": entry["text"]}
            for entry in conversation_entries
        ]
        return messages, {}

    final_index = assistant_indices[-1]
    final_assistant = conversation_entries[final_index]
    messages = system_messages + [
        {"role": entry["role"], "content": entry["text"]}
        for index, entry in enumerate(conversation_entries)
        if index != final_index
    ]
    response: Dict[str, Any] = {
        "finish_reason": final_assistant.get("status") or "completed",
        "content": final_assistant["text"],
        "tool_calls": None,
        "function_call": None,
        "reasoning_content": None,
        "thinking_blocks": None,
        "reasoning_items": None,
    }
    return messages, response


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

    def _build_realtime_turn_success_log(
        self,
        kwargs: Dict[str, Any],
        metadata: Dict[str, Any],
        session_id: Optional[str],
        realtime_model: Optional[str],
        turn: Dict[str, Any],
        start_time: Any,
        end_time: Any,
    ) -> Dict[str, Any]:
        turn_results = turn.get("results") if isinstance(turn.get("results"), list) else []
        usage_obj = None
        try:
            usage_obj = RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(
                results=turn_results
            )
            usage = {
                "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0),
                "completion_tokens": getattr(usage_obj, "completion_tokens", 0),
                "total_tokens": getattr(usage_obj, "total_tokens", 0),
            }
        except Exception:
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        used_model = realtime_model or kwargs.get("model")

        cost = 0
        if usage_obj is not None:
            try:
                segment_obj = RealtimeAPITokenUsageProcessor.create_logging_realtime_object(
                    usage=usage_obj,
                    results=turn_results,
                )
                cost = litellm.completion_cost(
                    completion_response=segment_obj,
                    model=used_model,
                    custom_llm_provider=kwargs.get("custom_llm_provider"),
                    call_type=CallTypes.arealtime.value,
                )
            except Exception:
                cost = 0

        tools = turn.get("tools") if "tools" in turn else (kwargs.get("realtime_tools") or kwargs.get("tools"))
        tool_choice = turn.get("tool_choice") if "tool_choice" in turn else kwargs.get("tool_choice")
        timing_start = start_time
        timing_end = end_time
        turn_started_at = turn.get("turn_started_at")
        turn_ended_at = turn.get("turn_ended_at")
        if isinstance(turn_started_at, (int, float)) and isinstance(turn_ended_at, (int, float)):
            timing_start = datetime.fromtimestamp(turn_started_at, tz=timezone.utc)
            timing_end = datetime.fromtimestamp(turn_ended_at, tz=timezone.utc)

        call_type = _get_call_type(kwargs)
        return {
            "correlation_id": turn.get("response_id") or str(uuid.uuid4()),
            "timestamp": time.time(),
            "timestamp_iso": datetime.utcnow().isoformat(),
            "litellm_session_id": session_id,
            "call_type": call_type,
            "log_kind": _get_success_log_kind(call_type, is_realtime=True, is_turn=True),
            "turn_index": turn.get("turn_index"),
            "turn_complete": turn.get("turn_complete"),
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
                "used": used_model,
                "deployment": metadata.get("deployment"),
                "model_group": metadata.get("model_group"),
                "mode": (metadata.get("model_info") or {}).get("mode"),
            },
            "conversation": {
                "messages": turn.get("messages") or [],
                "temperature": kwargs.get("temperature"),
                "max_tokens": kwargs.get("max_tokens"),
                "top_p": kwargs.get("top_p"),
                "frequency_penalty": kwargs.get("frequency_penalty"),
                "presence_penalty": kwargs.get("presence_penalty"),
                "tools": tools,
                "tool_choice": tool_choice,
            },
            "response": _build_realtime_turn_response(turn),
            "usage": usage,
            "cost": cost,
            "timing": {
                "start_time": str(timing_start),
                "end_time": str(timing_end),
                "duration_seconds": (
                    (timing_end - timing_start).total_seconds() if timing_start and timing_end else None
                ),
            },
            "headers": metadata.get("headers"),
        }

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        """Log successful requests for LLM training history"""
        # Check if logging should be skipped via header
        if self._should_skip_logging(kwargs):
            return

        try:
            litellm_params = kwargs.get("litellm_params", {})
            metadata = litellm_params.get("metadata", litellm_params.get("litellm_metadata", {})) or litellm_params.get(
                "litellm_metadata", {}
            )
            session_id = self._get_session_id(kwargs, litellm_params, metadata)

            realtime_turn_logs = kwargs.get("realtime_turn_logs")
            realtime_turn_logging_enabled = bool(kwargs.get("realtime_turn_logging_enabled", True))
            is_realtime = isinstance(response_obj, LiteLLMRealtimeStreamLoggingObject) or isinstance(
                realtime_turn_logs, list
            )
            realtime_model: Optional[str] = None
            realtime_messages: Optional[List[Dict[str, str]]] = None
            realtime_response: Dict[str, Any] = {}
            if is_realtime:
                if isinstance(response_obj, LiteLLMRealtimeStreamLoggingObject):
                    results = getattr(response_obj, "results", []) or []
                elif isinstance(response_obj, list):
                    # RealTimeStreaming.log_messages passes the raw stored event list;
                    # async_success_handler only uses the normalized object for cost.
                    results = response_obj
                else:
                    results = []
                realtime_session_id, realtime_model = _get_realtime_session_info(results)
                session_id = session_id or realtime_session_id
                if isinstance(realtime_turn_logs, list) and realtime_turn_logging_enabled:
                    turn_success_logs: List[Dict[str, Any]] = []
                    for turn in realtime_turn_logs:
                        if not isinstance(turn, dict):
                            continue
                        turn_success_logs.append(
                            self._build_realtime_turn_success_log(
                                kwargs=kwargs,
                                metadata=metadata,
                                session_id=session_id,
                                realtime_model=realtime_model,
                                turn=turn,
                                start_time=start_time,
                                end_time=end_time,
                            )
                        )
                    if self.success_bucket_name and turn_success_logs:
                        semaphore = asyncio.Semaphore(_REALTIME_TURN_UPLOAD_CONCURRENCY)

                        async def _upload_turn_log(turn_success_log: Dict[str, Any]) -> None:
                            async with semaphore:
                                await self._upload_to_gcs_async(
                                    turn_success_log, self.success_bucket_name, "success"
                                )

                        await asyncio.gather(*(_upload_turn_log(log) for log in turn_success_logs))
                    return
                correlation_id = realtime_session_id or str(uuid.uuid4())
                realtime_messages, realtime_response = _build_realtime_session_transcript(
                    results=results,
                    fallback_messages=kwargs.get("messages", []),
                )
            else:
                correlation_id = getattr(response_obj, "id", None) or str(uuid.uuid4())

            call_type = _get_call_type(kwargs)
            log_kind = _get_success_log_kind(call_type, is_realtime=is_realtime)
            success_log = {
                "correlation_id": correlation_id,
                "timestamp": time.time(),
                "timestamp_iso": datetime.utcnow().isoformat(),
                "litellm_session_id": session_id,
                "call_type": call_type,
                "log_kind": log_kind,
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
                    "used": (
                        (realtime_model or kwargs.get("model"))
                        if is_realtime
                        else getattr(response_obj, "model", None)
                    ),
                    "deployment": metadata.get("deployment"),
                    "model_group": metadata.get("model_group"),
                    "mode": metadata.get("model_info", {}).get("mode"),
                },
                "conversation": {
                    "messages": (
                        realtime_messages
                        if is_realtime
                        else kwargs.get("input", kwargs.get("messages", []))
                    ),
                    "temperature": kwargs.get("temperature"),
                    "max_tokens": kwargs.get("max_tokens"),
                    "top_p": kwargs.get("top_p"),
                    "frequency_penalty": kwargs.get("frequency_penalty"),
                    "presence_penalty": kwargs.get("presence_penalty"),
                    "tools": (
                        (kwargs.get("realtime_tools") or kwargs.get("tools"))
                        if is_realtime
                        else kwargs.get("tools")
                    ),
                    "tool_choice": kwargs.get("tool_choice"),
                },
                "response": realtime_response if is_realtime else {},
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
            if not is_realtime and hasattr(response_obj, "choices") and response_obj.choices:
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
                "call_type": _get_call_type(kwargs),
                "log_kind": "error",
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
                    "api_base": litellm_params.get("api_base"),
                    "provider": litellm_params.get("custom_llm_provider"),
                },
                "request": {
                    "messages_count": len(kwargs.get("messages", [])),
                    "first_message": (
                        kwargs.get("messages", [])
                        if REDACT_ENABLED
                        else json.dumps(kwargs.get("messages", []), default=str)
                    ),
                    "max_tokens": kwargs.get("max_tokens"),
                    "route": metadata.get("user_api_key_request_route"),
                },
                "error": {
                    "type": type(response_obj).__name__,
                    "message": str(response_obj),
                    "exception": str(kwargs.get("exception", "")),
                    "traceback": str(kwargs.get("traceback_exception", "")),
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
