from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

from litellm.integrations.gcs_bucket.gcs_logger import ProductionGCSLogger
from litellm.types.utils import LiteLLMRealtimeStreamLoggingObject, Usage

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
