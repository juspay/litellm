import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming
from litellm.litellm_core_utils.realtime_turn_logging import RealtimeTurnLogAccumulator


def _response_done(response_id, output, status="completed"):
    return {
        "type": "response.done",
        "response": {
            "id": response_id,
            "status": status,
            "output": output,
        },
    }


def _assistant_text(text):
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def _tool_call(call_id="call_1", name="get_weather", arguments='{"city": "Pune"}'):
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def _user_text(text):
    return {
        "type": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        },
    }


def test_accumulator_groups_tool_call_and_final_response_into_one_turn():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(
        {
            "type": "session.update",
            "session": {
                "instructions": "You are a helpful assistant.",
                "tools": [{"type": "function", "name": "get_weather"}],
                "tool_choice": "auto",
            },
        }
    )
    accumulator.collect_client_event(_user_text("What is the weather in Pune?"))
    accumulator.collect_backend_event(
        _response_done("resp_tool", [_tool_call()])
    )

    assert accumulator.turn_logs == []

    accumulator.collect_client_event(
        {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "28C",
            },
        }
    )
    accumulator.collect_backend_event(
        _response_done("resp_final", [_assistant_text("It is 28C in Pune.")])
    )

    assert len(accumulator.turn_logs) == 1
    turn = accumulator.turn_logs[0]
    assert turn["turn_complete"] is True
    assert turn["response_id"] == "resp_final"
    assert turn["response"]["content"] == "It is 28C in Pune."
    assert turn["messages"] == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the weather in Pune?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Pune"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "28C"},
    ]
    assert turn["tools"] == [{"type": "function", "name": "get_weather"}]
    assert turn["tool_choice"] == "auto"


def test_accumulator_keeps_interrupted_user_messages_in_same_turn():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(_user_text("First question"))
    accumulator.collect_client_event({"type": "response.cancel"})
    accumulator.collect_client_event(_user_text("Second question"))
    accumulator.collect_backend_event(_response_done("resp_tool", [_tool_call()]))
    accumulator.collect_client_event({"type": "response.cancel"})
    accumulator.collect_client_event(_user_text("Third question"))
    accumulator.collect_backend_event(
        _response_done("resp_final", [_assistant_text("Final answer")])
    )

    assert len(accumulator.turn_logs) == 1
    turn = accumulator.turn_logs[0]
    assert [message["role"] for message in turn["messages"]] == [
        "user",
        "user",
        "assistant",
        "user",
    ]
    assert [message["content"] for message in turn["messages"]] == [
        "First question",
        "Second question",
        None,
        "Third question",
    ]
    assert turn["response"]["content"] == "Final answer"
    assert turn["response_id"] == "resp_final"


def test_accumulator_ignores_empty_cancelled_response_but_keeps_partial_text():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(_user_text("Hello"))
    accumulator.collect_backend_event(_response_done("resp_cancelled_empty", [], status="cancelled"))

    assert accumulator.turn_logs == []

    accumulator.collect_backend_event(
        _response_done("resp_cancelled_partial", [_assistant_text("Partial")], status="cancelled")
    )
    accumulator.collect_backend_event(_response_done("resp_final", [_assistant_text("Done")]))

    assert len(accumulator.turn_logs) == 1
    turn = accumulator.turn_logs[0]
    assert [message["role"] for message in turn["messages"]] == ["user", "assistant"]
    assert turn["messages"][1]["content"] == "Partial"
    assert turn["response"]["content"] == "Done"


def test_accumulator_flushes_incomplete_turn_at_session_close():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(_user_text("Weather?"))
    accumulator.collect_backend_event(_response_done("resp_tool", [_tool_call()]))
    accumulator.collect_client_event(
        {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "28C",
            },
        }
    )

    turns = accumulator.finalize_and_get_turn_logs()

    assert len(turns) == 1
    assert turns[0]["turn_complete"] is False
    assert turns[0]["response"] == {}
    assert turns[0]["response_id"] is None
    assert [message["role"] for message in turns[0]["messages"]] == [
        "user",
        "assistant",
        "tool",
    ]
    assert accumulator.finalize_and_get_turn_logs() == turns


def test_accumulator_records_backend_transcription_as_user_message():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_backend_event(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "item_1",
            "transcript": "Spoken question",
        }
    )
    accumulator.collect_backend_event(
        _response_done("resp_final", [_assistant_text("Spoken answer")])
    )

    assert len(accumulator.turn_logs) == 1
    assert accumulator.turn_logs[0]["messages"] == [
        {"role": "user", "content": "Spoken question"}
    ]
    assert accumulator.turn_logs[0]["response"]["content"] == "Spoken answer"


def test_accumulator_replaces_and_clears_active_instructions():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(
        {"type": "session.update", "session": {"instructions": "Instruction A"}}
    )
    accumulator.collect_client_event(
        {"type": "session.update", "session": {"instructions": "Instruction B"}}
    )
    accumulator.collect_client_event(_user_text("Hello"))
    accumulator.collect_backend_event(
        _response_done("resp_1", [_assistant_text("Hi")])
    )

    first_turn = accumulator.turn_logs[0]
    assert [m for m in first_turn["messages"] if m["role"] == "system"] == [
        {"role": "system", "content": "Instruction B"}
    ]

    accumulator.collect_client_event(
        {"type": "session.update", "session": {"instructions": ""}}
    )
    accumulator.collect_client_event(_user_text("Again"))
    accumulator.collect_backend_event(
        _response_done("resp_2", [_assistant_text("Hello again")])
    )

    second_turn = accumulator.turn_logs[1]
    assert [m for m in second_turn["messages"] if m["role"] == "system"] == []


def test_accumulator_omits_unobserved_tools_and_tool_choice():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(_user_text("Hello"))
    accumulator.collect_backend_event(
        _response_done("resp_1", [_assistant_text("Hi")])
    )

    turn = accumulator.turn_logs[0]
    assert "tools" not in turn
    assert "tool_choice" not in turn


def test_accumulator_records_per_turn_timestamps():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(_user_text("Hello"))
    accumulator.collect_backend_event(
        _response_done("resp_1", [_assistant_text("Hi")])
    )

    turn = accumulator.turn_logs[0]
    assert isinstance(turn["turn_started_at"], float)
    assert isinstance(turn["turn_ended_at"], float)
    assert turn["turn_ended_at"] >= turn["turn_started_at"]


def test_incomplete_turn_uses_last_event_timestamp_not_flush_time(monkeypatch):
    ticks = iter([100.0, 102.0, 200.0])
    monkeypatch.setattr(
        "litellm.litellm_core_utils.realtime_turn_logging.time.time",
        lambda: next(ticks),
    )
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(_user_text("Hello"))
    accumulator.collect_backend_event(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "item_1",
            "transcript": "Hello",
        }
    )
    accumulator.flush_pending_turn()

    turn = accumulator.turn_logs[0]
    assert turn["turn_started_at"] == 100.0
    assert turn["turn_ended_at"] == 102.0
    assert turn["turn_ended_at"] - turn["turn_started_at"] == 2.0


def test_accumulator_starts_new_log_after_completed_turn():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(_user_text("First question"))
    accumulator.collect_backend_event(
        _response_done("resp_1", [_assistant_text("First answer")])
    )
    accumulator.collect_client_event(_user_text("Second question"))
    accumulator.collect_backend_event(
        _response_done("resp_2", [_assistant_text("Second answer")])
    )

    assert len(accumulator.turn_logs) == 2
    assert accumulator.turn_logs[0]["messages"] == [
        {"role": "user", "content": "First question"}
    ]
    assert accumulator.turn_logs[1]["messages"] == [
        {"role": "user", "content": "Second question"}
    ]


def test_accumulator_empty_session_returns_no_turns():
    accumulator = RealtimeTurnLogAccumulator()
    accumulator.collect_client_event(
        {"type": "session.update", "session": {"instructions": "Instruction A"}}
    )

    assert accumulator.finalize_and_get_turn_logs() == []


@pytest.mark.asyncio
async def test_streaming_does_not_collect_excluded_backend_events():
    client_ws = MagicMock()
    client_ws.scope = {"headers": []}
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.success_handler = MagicMock()
    streaming = RealTimeStreaming(client_ws, MagicMock(), logging_obj)
    streaming.logged_real_time_event_types = ["session.created"]

    streaming.store_message(
        _response_done("resp_final", [_assistant_text("Should not be captured")])
    )
    streaming.store_message(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "item_1",
            "transcript": "Should not be captured",
        }
    )

    assert streaming._realtime_turn_logging.finalize_and_get_turn_logs() == []


@pytest.mark.asyncio
async def test_streaming_collects_filtered_transcription_for_turn_logs():
    client_ws = MagicMock()
    client_ws.scope = {"headers": []}
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.success_handler = MagicMock()
    streaming = RealTimeStreaming(client_ws, MagicMock(), logging_obj)
    streaming.logged_real_time_event_types = ["response.done"]

    streaming.store_message(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "item_1",
            "transcript": "What is the weather?",
        }
    )
    streaming.store_message(_response_done("resp_final", [_assistant_text("It is sunny.")]))
    await streaming.log_messages()

    details = logging_obj.model_call_details
    assert details["realtime_turn_logging_enabled"] is True
    assert details["realtime_turn_logs"][0]["messages"] == [
        {"role": "user", "content": "What is the weather?"}
    ]
    assert details["realtime_turn_logs"][0]["response"]["content"] == "It is sunny."
    assert [message["type"] for message in streaming.messages] == ["response.done"]


@pytest.mark.asyncio
async def test_streaming_marks_turn_logging_disabled_when_response_done_filtered():
    client_ws = MagicMock()
    client_ws.scope = {"headers": []}
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.success_handler = MagicMock()
    streaming = RealTimeStreaming(client_ws, MagicMock(), logging_obj)
    streaming.logged_real_time_event_types = ["session.created"]

    streaming.store_input(json.dumps(_user_text("Hello")))
    streaming.store_message(
        _response_done("resp_final", [_assistant_text("Should not be captured")])
    )
    await streaming.log_messages()

    details = logging_obj.model_call_details
    assert details["realtime_turn_logs"] == []
    assert details["realtime_turn_logging_enabled"] is False
    assert details["messages"] == [{"role": "user", "content": "Hello"}]


@pytest.mark.asyncio
async def test_streaming_exposes_turn_logs_on_log_messages():
    client_ws = MagicMock()
    client_ws.scope = {"headers": []}
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.success_handler = MagicMock()
    streaming = RealTimeStreaming(client_ws, MagicMock(), logging_obj)

    streaming.store_input(json.dumps(_user_text("Hello")))
    streaming.store_message(_response_done("resp_final", [_assistant_text("Hi")]))
    await streaming.log_messages()

    turn_logs = logging_obj.model_call_details["realtime_turn_logs"]
    assert logging_obj.model_call_details["realtime_turn_logging_enabled"] is True
    assert len(turn_logs) == 1
    assert turn_logs[0]["response_id"] == "resp_final"
    assert turn_logs[0]["response"]["content"] == "Hi"
