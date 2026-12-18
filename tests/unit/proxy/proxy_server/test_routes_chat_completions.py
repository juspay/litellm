"""Behavior pins for ``proxy_server.py`` chat-completions routes.

Pins (PR2):
    - POST /v1/chat/completions
    - POST /chat/completions
    - POST /engines/{model:path}/chat/completions
    - POST /openai/deployments/{model:path}/chat/completions
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import anyio
import httpx
import pytest
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict

from litellm.proxy import common_request_processing, proxy_server

from .conftest import SlowProvider, normalize  # type: ignore[import-not-found]


class _LoggedError(BaseModel):
    model_config = ConfigDict(frozen=True)

    error_code: str


class _LoggedMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    error_information: _LoggedError


HAPPY_RESPONSE = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Hello from mock"},
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
def patched_chat(monkeypatch):
    """Stub chat-completions pipeline at ProxyBaseLLMRequestProcessing."""
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock()))

    async def _fake_process(self, *args, **kwargs):
        return dict(HAPPY_RESPONSE)

    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "base_process_llm_request",
        _fake_process,
    )
    yield


@pytest.fixture
def patched_chat_error(monkeypatch):
    """Variant that makes the pipeline raise -> 400 via _handle_llm_api_exception."""
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock()))

    from litellm.proxy._types import ProxyException

    async def _raise(self, *args, **kwargs):
        raise ValueError("boom")

    async def _handler(self, *, e, user_api_key_dict, proxy_logging_obj):
        return ProxyException(message="boom", type="bad_request_error", param="model", code=400)

    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "base_process_llm_request",
        _raise,
    )
    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "handle_llm_api_exception",
        _handler,
    )
    yield


_CHAT_PATHS = [
    "/v1/chat/completions",
    "/chat/completions",
    "/engines/gpt-4/chat/completions",
    "/openai/deployments/gpt-4/chat/completions",
]


@pytest.mark.parametrize("path", _CHAT_PATHS)
def test_chat_completion_happy_path(client, auth_as, patched_chat, path):
    """Pins all four ``POST .../chat/completions`` aliases (happy path).

    Covers ``POST /v1/chat/completions``, ``POST /chat/completions``,
    ``POST /engines/{model:path}/chat/completions``, and
    ``POST /openai/deployments/{model:path}/chat/completions``.
    """
    payload = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "object": "chat.completion",
        "created": "<VOLATILE>",
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello from mock"},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def test_an_azure_chat_stream_cut_answers_the_client_with_the_error_line_alone(client, auth_as, azure_stream_cut):
    payload = {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    with auth_as():
        response = client.post("/v1/chat/completions", json=payload)
    _, error_frame, done = response.text.removesuffix("\n\n").split("\n\n")
    assert response.status_code == 200
    assert json.loads(error_frame.removeprefix("data: "))["error"]["message"] == (
        "litellm.APIConnectionError: AzureException APIConnectionError - Response payload is not completed"
    )
    assert done == "data: [DONE]"


@pytest.mark.parametrize("path", _CHAT_PATHS)
def test_chat_completion_pipeline_error(client, auth_as, patched_chat_error, path):
    """Pins all four ``POST .../chat/completions`` aliases (error: 400).

    Covers ``POST /v1/chat/completions``, ``POST /chat/completions``,
    ``POST /engines/{model:path}/chat/completions``, and
    ``POST /openai/deployments/{model:path}/chat/completions``.
    """
    payload = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 400
    assert "error" in response.json() or response.text != ""


async def _cancel_mid_answer(client: httpx.AsyncClient, path: str, body: Mapping[str, object]) -> None:
    async def send() -> None:
        _ = await client.post(path, json=dict(body))

    async with anyio.create_task_group() as requests:
        requests.start_soon(send)
        await asyncio.sleep(0.5)
        requests.cancel_scope.cancel()


_SLOW_ROUTES: Final = (
    ("/v1/chat/completions", {"model": "slow-model", "messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/messages", {"model": "slow-model", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/responses", {"model": "slow-model", "input": "hi"}),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), _SLOW_ROUTES)
async def test_a_request_cancelled_while_the_model_answers_writes_a_499_spend_row(
    app: FastAPI,
    auth_as: Callable[[], AbstractContextManager[object]],
    slow_provider: SlowProvider,
    path: str,
    body: Mapping[str, object],
) -> None:
    with auth_as():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            await _cancel_mid_answer(client, path, body)
    for _ in range(50):
        if slow_provider.spend_rows():
            break
        await asyncio.sleep(0.05)

    rows: Final = slow_provider.spend_rows()
    assert [row["status"] for row in rows] == ["failure"]
    assert _LoggedMetadata.model_validate_json(rows[0]["metadata"]).error_information.error_code == "499"


@pytest.mark.asyncio
async def test_a_request_cancelled_while_the_model_answers_frees_the_keys_only_parallel_slot(
    app: FastAPI, auth_as: Callable[..., AbstractContextManager[object]], slow_provider: SlowProvider
) -> None:
    path, body = _SLOW_ROUTES[0]
    with auth_as(max_parallel_requests=1):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            await _cancel_mid_answer(client, path, body)
            slow_provider.answer_now.set()
            next_request: Final = await client.post(path, json=dict(body))

    assert next_request.status_code == 200, next_request.text
