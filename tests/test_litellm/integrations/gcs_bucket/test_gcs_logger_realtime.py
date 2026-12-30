from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

from litellm.integrations.gcs_bucket.gcs_logger import ProductionGCSLogger
from litellm.types.utils import LiteLLMRealtimeStreamLoggingObject, ModelResponse, Usage

ENV_KEYS = (
    "GCS_SUCCESS_BUCKET_NAME",
    "GCS_ERROR_BUCKET_NAME",
    "GCS_LOG_ENCRYPTION_PUBLIC_KEY_PATH",
    "GCS_LOG_ENCRYPTION_KMS_KEY_RESOURCE",
    "GCS_LOG_ENCRYPTION_KMS_KEY",
)


def _make_logger(monkeypatch) -> ProductionGCSLogger:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GCS_SUCCESS_BUCKET_NAME", "test-success")
    monkeypatch.setenv("GCS_ERROR_BUCKET_NAME", "test-error")
    logger = ProductionGCSLogger()
    logger.success_bucket_name = "test-success"
    logger.error_bucket_name = "test-error"
    logger._upload_to_gcs_async = AsyncMock()
    return logger


def _make_logging_object(results):
    return LiteLLMRealtimeStreamLoggingObject(
        results=results,
        usage=Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
    )


def _make_kwargs(messages):
    return {
        "model": "openai/juspay-sts",
        "messages": messages,
        "call_type": "_arealtime",
        "litellm_params": {
            "metadata": {
                "model_group": "openai/juspay-sts",
                "deployment": "juspay-sts-deployment",
                "model_info": {"mode": "realtime"},
                "user_api_key_user_email": "jane.doe@example.com",
            }
        },
    }


def _user_item(item_id: str):
    return {
        "type": "conversation.item.added",
        "item": {
            "id": item_id,
            "type": "message",
            "role": "user",
            "content": [{"type": "input_audio", "transcript": None}],
        },
    }


def _assistant_item(item_id: str, transcript: str = ""):
    return {
        "type": "conversation.item.added",
        "item": {
            "id": item_id,
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_audio", "transcript": transcript}],
        },
    }


def _completed(item_id: str, transcript: str):
    return {
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": item_id,
        "transcript": transcript,
    }


def _response_done(item_id: str, transcript: str, **response_fields):
    response = {
        "status": "completed",
        "output": [
            {
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_audio", "transcript": transcript}],
            }
        ],
    }
    response.update(response_fields)
    return {"type": "response.done", "response": response}


async def _single_upload(logger: ProductionGCSLogger):
    logger._upload_to_gcs_async.assert_awaited_once()
    args = logger._upload_to_gcs_async.await_args.args
    assert args[1] == "test-success"
    assert args[2] == "success"
    return args[0]


async def test_realtime_success_log_builds_one_session_record(monkeypatch):
    logger = _make_logger(monkeypatch)
    results = [
        {"type": "session.created", "session": {"id": "sess_test", "model": "juspay-multilingual-v2v"}},
        _user_item("item_u1"),
        _completed("item_u1", "Hello"),
        _assistant_item("item_a1"),
        _response_done("item_a1", "Hi there."),
        _user_item("item_u2"),
        _completed("item_u2", "What is the weather?"),
        _assistant_item("item_a2"),
        _response_done("item_a2", "It is sunny."),
    ]
    kwargs = _make_kwargs(
        [
            {"role": "system", "content": "You are a helpful voice assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": "What is the weather?"},
        ]
    )
    start = datetime.now(timezone.utc)
    await logger.async_log_success_event(
        kwargs, _make_logging_object(results), start, start + timedelta(seconds=5)
    )

    payload = await _single_upload(logger)
    assert payload["correlation_id"] == "sess_test"
    assert payload["litellm_session_id"] == "sess_test"
    assert payload["call_type"] == "_arealtime"
    assert payload["log_kind"] == "realtime_session"
    assert payload["model"]["requested"] == "openai/juspay-sts"
    assert payload["model"]["used"] == "juspay-multilingual-v2v"
    assert payload["conversation"]["messages"] == [
        {"role": "system", "content": "You are a helpful voice assistant."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there."},
        {"role": "user", "content": "What is the weather?"},
    ]
    assert payload["response"]["content"] == "It is sunny."
    assert payload["response"]["finish_reason"] == "completed"
    assert payload["usage"] == {
        "prompt_tokens": 20,
        "completion_tokens": 10,
        "total_tokens": 30,
    }


async def test_realtime_success_log_keeps_record_without_assistant_text(monkeypatch):
    logger = _make_logger(monkeypatch)
    results = [
        {"type": "session.created", "session": {"id": "sess_no_reply", "model": "juspay-multilingual-v2v"}},
        _user_item("item_u1"),
        _completed("item_u1", "Hello"),
    ]
    kwargs = _make_kwargs([{"role": "user", "content": "Hello"}])
    start = datetime.now(timezone.utc)
    await logger.async_log_success_event(
        kwargs, _make_logging_object(results), start, start + timedelta(seconds=1)
    )

    payload = await _single_upload(logger)
    assert payload["correlation_id"] == "sess_no_reply"
    assert payload["conversation"]["messages"] == [{"role": "user", "content": "Hello"}]
    assert payload["response"] == {}


async def test_realtime_success_log_uses_x_juspay_session_fallback(monkeypatch):
    logger = _make_logger(monkeypatch)
    results = [
        _user_item("item_u1"),
        _completed("item_u1", "Hello"),
        _assistant_item("item_a1"),
        _response_done(
            "item_a1",
            "Hi there.",
            model="juspay-multilingual-v2v",
            x_juspay={"session_id": "sess_from_response"},
        ),
    ]
    kwargs = _make_kwargs([{"role": "user", "content": "Hello"}])
    start = datetime.now(timezone.utc)
    await logger.async_log_success_event(
        kwargs, _make_logging_object(results), start, start + timedelta(seconds=1)
    )

    payload = await _single_upload(logger)
    assert payload["correlation_id"] == "sess_from_response"
    assert payload["litellm_session_id"] == "sess_from_response"
    assert payload["model"]["used"] == "juspay-multilingual-v2v"
    assert payload["response"]["content"] == "Hi there."


async def test_realtime_success_log_handles_text_input_and_output(monkeypatch):
    logger = _make_logger(monkeypatch)
    results = [
        {"type": "session.created", "session": {"id": "sess_text", "model": "realtime-text-model"}},
        {
            "type": "conversation.item.added",
            "item": {
                "id": "item_u1",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Hello by text"}],
            },
        },
        {
            "type": "response.done",
            "response": {
                "status": "completed",
                "output": [
                    {
                        "id": "item_a1",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hello by text back"}],
                    }
                ],
            },
        },
    ]
    kwargs = _make_kwargs([{"role": "user", "content": "Hello by text"}])
    start = datetime.now(timezone.utc)
    await logger.async_log_success_event(
        kwargs, _make_logging_object(results), start, start + timedelta(seconds=1)
    )

    payload = await _single_upload(logger)
    assert payload["conversation"]["messages"] == [{"role": "user", "content": "Hello by text"}]
    assert payload["response"]["content"] == "Hello by text back"


def _response_done_event(
    response_id: str,
    input_tokens: int = 20,
    output_tokens: int = 10,
    text: str = "",
):
    return {
        "type": "response.done",
        "response": {
            "id": response_id,
            "status": "completed",
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            "output": [
                {
                    "id": f"item_{response_id}",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
        },
    }


def _make_turn(
    messages,
    response,
    response_id,
    results,
    turn_index=1,
    turn_complete=True,
    tools=None,
    turn_started_at=None,
    turn_ended_at=None,
):
    turn = {
        "turn_index": turn_index,
        "turn_complete": turn_complete,
        "response_id": response_id,
        "messages": messages,
        "response": response,
        "tools": tools or [],
        "tool_choice": None,
        "results": results,
    }
    if turn_started_at is not None:
        turn["turn_started_at"] = turn_started_at
    if turn_ended_at is not None:
        turn["turn_ended_at"] = turn_ended_at
    return turn


async def test_realtime_turn_logs_upload_one_object_per_turn(monkeypatch):
    logger = _make_logger(monkeypatch)
    session_results = [
        {"type": "session.created", "session": {"id": "sess_turns", "model": "juspay-multilingual-v2v"}}
    ]
    turn1 = _make_turn(
        messages=[{"role": "user", "content": "Hello"}],
        response={"finish_reason": "completed", "content": "Hi there."},
        response_id="resp_1",
        results=[_response_done_event("resp_1", input_tokens=10, output_tokens=5, text="Hi there.")],
        turn_index=1,
    )
    turn2 = _make_turn(
        messages=[{"role": "user", "content": "What is the weather?"}],
        response={"finish_reason": "completed", "content": "It is sunny."},
        response_id="resp_2",
        results=[_response_done_event("resp_2", input_tokens=30, output_tokens=15, text="It is sunny.")],
        turn_index=2,
    )
    kwargs = _make_kwargs([])
    kwargs["realtime_turn_logs"] = [turn1, turn2]
    start = datetime.now(timezone.utc)

    await logger.async_log_success_event(
        kwargs,
        _make_logging_object(session_results),
        start,
        start + timedelta(seconds=5),
    )

    assert logger._upload_to_gcs_async.await_count == 2
    payloads = [call.args[0] for call in logger._upload_to_gcs_async.await_args_list]
    assert [payload["correlation_id"] for payload in payloads] == ["resp_1", "resp_2"]
    assert [payload["turn_index"] for payload in payloads] == [1, 2]
    assert all(payload["call_type"] == "_arealtime" for payload in payloads)
    assert all(payload["log_kind"] == "realtime_turn" for payload in payloads)
    assert all(payload["turn_complete"] is True for payload in payloads)
    assert payloads[0]["conversation"]["messages"] == [{"role": "user", "content": "Hello"}]
    assert payloads[0]["response"]["content"] == "U: Hello\nA: Hi there."
    assert payloads[1]["response"]["content"] == "U: What is the weather?\nA: It is sunny."
    assert payloads[0]["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    assert payloads[1]["usage"] == {
        "prompt_tokens": 30,
        "completion_tokens": 15,
        "total_tokens": 45,
    }


async def test_realtime_turn_logs_include_tool_call_and_incomplete_turn(monkeypatch):
    logger = _make_logger(monkeypatch)
    session_results = [
        {"type": "session.created", "session": {"id": "sess_tool", "model": "juspay-multilingual-v2v"}}
    ]
    tool_call_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Pune"}'},
            }
        ],
    }
    final_turn = _make_turn(
        messages=[
            {"role": "user", "content": "Weather?"},
            tool_call_message,
            {"role": "tool", "tool_call_id": "call_1", "content": "28C"},
        ],
        response={"finish_reason": "completed", "content": "It is 28C."},
        response_id="resp_tool_final",
        results=[_response_done_event("resp_tool_final", text="It is 28C.")],
        turn_index=1,
    )
    incomplete_turn = _make_turn(
        messages=[
            {"role": "user", "content": "Another question"},
            tool_call_message,
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ],
        response={},
        response_id=None,
        results=[_response_done_event("resp_tool_only", text="")],
        turn_index=2,
        turn_complete=False,
    )
    kwargs = _make_kwargs([])
    kwargs["realtime_turn_logs"] = [final_turn, incomplete_turn]
    start = datetime.now(timezone.utc)

    await logger.async_log_success_event(
        kwargs,
        _make_logging_object(session_results),
        start,
        start + timedelta(seconds=5),
    )

    assert logger._upload_to_gcs_async.await_count == 2
    payloads = [call.args[0] for call in logger._upload_to_gcs_async.await_args_list]
    assert payloads[0]["conversation"]["messages"][1]["tool_calls"] == tool_call_message["tool_calls"]
    assert payloads[0]["conversation"]["messages"][2] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "28C",
    }
    assert payloads[0]["response"]["content"] == "U: Weather?\nA: It is 28C."
    assert payloads[1]["response"] == {}
    assert payloads[1]["turn_complete"] is False
    assert payloads[1]["correlation_id"] != "sess_tool"


async def test_realtime_turn_response_content_keeps_user_order_and_excludes_tools(monkeypatch):
    logger = _make_logger(monkeypatch)
    session_results = [
        {"type": "session.created", "session": {"id": "sess_ua", "model": "juspay-multilingual-v2v"}}
    ]
    turn = _make_turn(
        messages=[
            {"role": "system", "content": "System"},
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Partial"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "28C"},
            {"role": "user", "content": "Second"},
        ],
        response={"finish_reason": "completed", "content": "Final"},
        response_id="resp_ua",
        results=[_response_done_event("resp_ua", text="Final")],
    )
    kwargs = _make_kwargs([])
    kwargs["realtime_turn_logs"] = [turn]
    start = datetime.now(timezone.utc)

    await logger.async_log_success_event(
        kwargs,
        _make_logging_object(session_results),
        start,
        start + timedelta(seconds=1),
    )

    payload = logger._upload_to_gcs_async.await_args.args[0]
    assert payload["response"]["content"] == "U: First\nU: Second\nA: Final"
    assert payload["conversation"]["messages"] == turn["messages"]


async def test_realtime_turn_logs_uploaded_when_response_obj_is_raw_event_list(monkeypatch):
    logger = _make_logger(monkeypatch)
    results = [
        {"type": "session.created", "session": {"id": "sess_raw", "model": "juspay-multilingual-v2v"}}
    ]
    turn = _make_turn(
        messages=[{"role": "user", "content": "Hello"}],
        response={"finish_reason": "completed", "content": "Hi there."},
        response_id="resp_raw",
        results=[_response_done_event("resp_raw", text="Hi there.")],
    )
    kwargs = _make_kwargs([])
    kwargs["realtime_turn_logs"] = [turn]
    start = datetime.now(timezone.utc)

    # RealTimeStreaming.log_messages passes the raw event list; the normalized
    # LiteLLMRealtimeStreamLoggingObject is only used for cost calculation.
    await logger.async_log_success_event(
        kwargs,
        results,
        start,
        start + timedelta(seconds=1),
    )

    logger._upload_to_gcs_async.assert_awaited_once()
    payload = logger._upload_to_gcs_async.await_args.args[0]
    assert payload["correlation_id"] == "resp_raw"
    assert payload["litellm_session_id"] == "sess_raw"
    assert payload["turn_index"] == 1


async def test_realtime_turn_cost_uses_backend_realtime_model(monkeypatch):
    logger = _make_logger(monkeypatch)
    captured = {}

    def fake_completion_cost(completion_response=None, model=None, **kwargs):
        captured["model"] = model
        return 1.25

    monkeypatch.setattr("litellm.completion_cost", fake_completion_cost)
    session_results = [
        {"type": "session.created", "session": {"id": "sess_cost", "model": "backend-realtime-model"}}
    ]
    turn = _make_turn(
        messages=[{"role": "user", "content": "Hello"}],
        response={"finish_reason": "completed", "content": "Hi there."},
        response_id="resp_cost",
        results=[_response_done_event("resp_cost", text="Hi there.")],
    )
    kwargs = _make_kwargs([])
    kwargs["model"] = "requested-alias"
    kwargs["realtime_turn_logs"] = [turn]
    start = datetime.now(timezone.utc)

    await logger.async_log_success_event(
        kwargs,
        _make_logging_object(session_results),
        start,
        start + timedelta(seconds=2),
    )

    payload = logger._upload_to_gcs_async.await_args.args[0]
    assert captured["model"] == "backend-realtime-model"
    assert payload["model"]["requested"] == "requested-alias"
    assert payload["model"]["used"] == "backend-realtime-model"
    assert payload["cost"] == 1.25


async def test_realtime_turn_timing_uses_turn_timestamps(monkeypatch):
    logger = _make_logger(monkeypatch)
    session_results = [{"type": "session.created", "session": {"id": "sess_timing"}}]
    turn_started_at = 1700000000.0
    turn_ended_at = turn_started_at + 3.5
    turn = _make_turn(
        messages=[{"role": "user", "content": "Hello"}],
        response={"finish_reason": "completed", "content": "Hi there."},
        response_id="resp_timing",
        results=[_response_done_event("resp_timing", text="Hi there.")],
        turn_started_at=turn_started_at,
        turn_ended_at=turn_ended_at,
    )
    kwargs = _make_kwargs([])
    kwargs["litellm_params"]["metadata"]["llm_api_duration_ms"] = 9000
    kwargs["realtime_turn_logs"] = [turn]
    start = datetime.now(timezone.utc)

    await logger.async_log_success_event(
        kwargs,
        _make_logging_object(session_results),
        start,
        start + timedelta(seconds=90),
    )

    payload = logger._upload_to_gcs_async.await_args.args[0]
    assert payload["timing"]["start_time"] == str(
        datetime.fromtimestamp(turn_started_at, tz=timezone.utc)
    )
    assert payload["timing"]["duration_seconds"] == 3.5
    assert "llm_api_duration_ms" not in payload["timing"]


async def test_realtime_turn_tools_fallback_when_turn_omits_tools(monkeypatch):
    logger = _make_logger(monkeypatch)
    session_results = [{"type": "session.created", "session": {"id": "sess_tools"}}]
    turn = _make_turn(
        messages=[{"role": "user", "content": "Hello"}],
        response={"finish_reason": "completed", "content": "Hi there."},
        response_id="resp_tools",
        results=[_response_done_event("resp_tools", text="Hi there.")],
    )
    turn.pop("tools")
    turn.pop("tool_choice")
    kwargs = _make_kwargs([])
    kwargs["tools"] = [{"type": "function", "name": "get_weather"}]
    kwargs["tool_choice"] = "auto"
    kwargs["realtime_turn_logs"] = [turn]
    start = datetime.now(timezone.utc)

    await logger.async_log_success_event(
        kwargs,
        _make_logging_object(session_results),
        start,
        start + timedelta(seconds=1),
    )

    payload = logger._upload_to_gcs_async.await_args.args[0]
    assert payload["conversation"]["tools"] == [{"type": "function", "name": "get_weather"}]
    assert payload["conversation"]["tool_choice"] == "auto"


async def test_realtime_turn_logging_disabled_falls_back_to_session_record(monkeypatch):
    logger = _make_logger(monkeypatch)
    results = [
        {"type": "session.created", "session": {"id": "sess_fallback", "model": "juspay-multilingual-v2v"}},
        _user_item("item_u1"),
        _completed("item_u1", "Hello"),
    ]
    kwargs = _make_kwargs([{"role": "user", "content": "Hello"}])
    kwargs["realtime_turn_logs"] = []
    kwargs["realtime_turn_logging_enabled"] = False
    start = datetime.now(timezone.utc)

    await logger.async_log_success_event(
        kwargs,
        results,
        start,
        start + timedelta(seconds=3),
    )

    payload = await _single_upload(logger)
    assert payload["correlation_id"] == "sess_fallback"
    assert payload["call_type"] == "_arealtime"
    assert payload["log_kind"] == "realtime_session"
    assert payload["conversation"]["messages"] == [{"role": "user", "content": "Hello"}]
    assert "turn_index" not in payload


async def test_realtime_empty_turn_logs_do_not_fall_back_to_session_record(monkeypatch):
    logger = _make_logger(monkeypatch)
    kwargs = _make_kwargs([])
    kwargs["realtime_turn_logs"] = []
    start = datetime.now(timezone.utc)

    await logger.async_log_success_event(
        kwargs,
        _make_logging_object([{"type": "session.created", "session": {"id": "sess_empty"}}]),
        start,
        start + timedelta(seconds=1),
    )

    logger._upload_to_gcs_async.assert_not_awaited()


async def test_chat_success_log_has_call_type_and_log_kind(monkeypatch):
    logger = _make_logger(monkeypatch)
    response_obj = ModelResponse(
        id="chatcmpl_test",
        object="chat.completion",
        created=1234567890,
        model="gpt-4o",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop",
            }
        ],
        usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    )
    kwargs = _make_kwargs([{"role": "user", "content": "Hi"}])
    kwargs["call_type"] = "acompletion"
    kwargs["model"] = "gpt-4o"
    kwargs["litellm_params"]["metadata"]["model_info"] = {"mode": "chat"}
    start = datetime.now(timezone.utc)

    await logger.async_log_success_event(
        kwargs,
        response_obj,
        start,
        start + timedelta(seconds=1),
    )

    payload = await _single_upload(logger)
    assert payload["call_type"] == "acompletion"
    assert payload["log_kind"] == "chat_completion"
    assert payload["type"] == "SUCCESS"


async def test_failure_log_has_call_type_and_log_kind(monkeypatch):
    logger = _make_logger(monkeypatch)
    kwargs = _make_kwargs([{"role": "user", "content": "Hi"}])
    kwargs["call_type"] = "_arealtime"
    kwargs["exception"] = "boom"
    start = datetime.now(timezone.utc)

    await logger.async_log_failure_event(
        kwargs,
        Exception("boom"),
        start,
        start + timedelta(seconds=1),
    )

    logger._upload_to_gcs_async.assert_awaited_once()
    args = logger._upload_to_gcs_async.await_args.args
    assert args[1] == "test-error"
    assert args[2] == "error"
    payload = args[0]
    assert payload["call_type"] == "_arealtime"
    assert payload["log_kind"] == "error"
