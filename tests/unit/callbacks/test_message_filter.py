import sys
from unittest.mock import MagicMock

import pytest

import litellm
from litellm.callbacks.message_filter import MessageFilterProd, message_filter_prod
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.types_utils.utils import get_instance_fn

HEADER = "x-anthropic-billing-header: cc_version=2.1; cch=a1b2c3;"


async def _run(data: dict) -> dict:
    result = await message_filter_prod.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        cache=MagicMock(),
        data=data,
        call_type="anthropic_messages",
    )
    assert isinstance(result, dict)
    return result


def test_the_production_config_string_loads_the_filter_instance():
    assert get_instance_fn("litellm.callbacks.message_filter.message_filter_prod") is message_filter_prod
    assert isinstance(message_filter_prod, MessageFilterProd)


def test_loading_the_filter_from_config_keeps_already_registered_callbacks(monkeypatch):
    registered = ["already-registered"]
    monkeypatch.setattr(litellm, "callbacks", registered)
    for name in ("litellm.callbacks.message_filter", "litellm.callbacks"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    instance = get_instance_fn("litellm.callbacks.message_filter.message_filter_prod")

    assert litellm.callbacks is registered
    assert registered == ["already-registered"]
    assert type(instance).__name__ == "MessageFilterProd"


@pytest.mark.asyncio
async def test_billing_header_blocks_are_removed_from_system_and_messages():
    data = {
        "system": [{"type": "text", "text": HEADER}, {"type": "text", "text": "You are Claude Code."}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": HEADER}, {"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": "hello"},
        ],
    }

    result = await _run(data)

    assert result["system"] == [{"type": "text", "text": "You are Claude Code."}]
    assert result["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": "hello"},
    ]


@pytest.mark.asyncio
async def test_a_message_or_system_left_empty_by_the_filter_is_dropped():
    data = {
        "system": HEADER,
        "messages": [
            {"role": "user", "content": HEADER},
            {"role": "user", "content": [{"type": "text", "text": HEADER}]},
            {"role": "user", "content": "keep me"},
        ],
    }

    result = await _run(data)

    assert result["system"] is None
    assert result["messages"] == [{"role": "user", "content": "keep me"}]


@pytest.mark.asyncio
async def test_requests_without_the_header_prefix_are_left_untouched():
    messages = [
        {"role": "user", "content": f"quoted later: {HEADER}"},
        {"role": "user", "content": [{"type": "image_url", "text": HEADER}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
    ]
    data = {"system": "You are helpful.", "messages": messages}

    result = await _run(data)

    assert result["messages"] is messages
    assert result["system"] == "You are helpful."
