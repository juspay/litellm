"""The two reasoning channels the proxy pre-call layer sets reach self-hosted backends on the wire.

`reasoning_effort` must stay a top-level field (vLLM's Harmony path reads it) and `chat_template_kwargs` must arrive
whole (template-driven models read it), for a Moonshot reasoning model and every model behind the generic openai_like providers.
"""

import json
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.bedrock.chat.chat_completions.transformation import AmazonBedrockRuntimeChatCompletionsConfig
from litellm.llms.openai_like.chat.transformation import OpenAILikeChatConfig

_CHANNELS: Final = {
    "reasoning_effort": "max",
    "chat_template_kwargs": {"enable_thinking": True, "thinking": True, "reasoning_effort": "max"},
}
_COMPLETION: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _sent_channels(url: str, model: str, api_base: str | None = None) -> Mapping[str, object]:
    with respx.mock:
        route: Final = respx.post(url).mock(return_value=httpx.Response(200, json=_COMPLETION))
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            api_key="sk-test",
            api_base=api_base,
            **_CHANNELS,
        )
        body: Final = json.loads(route.calls.last.request.content)
    return {key: body.get(key) for key in _CHANNELS}


@pytest.fixture(autouse=True)
def _http_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)


def test_a_moonshot_reasoning_model_forwards_both_reasoning_channels() -> None:
    sent: Final = _sent_channels("https://api.moonshot.ai/v1/chat/completions", "moonshot/kimi-latest")

    assert sent == _CHANNELS


def test_a_generic_openai_compatible_provider_forwards_both_reasoning_channels() -> None:
    sent: Final = _sent_channels(
        "https://vllm.internal.example/v1/chat/completions",
        "lambda_ai/Qwen3-235B-A22B",
        api_base="https://vllm.internal.example/v1",
    )

    assert sent == _CHANNELS


def test_the_generic_config_declares_reasoning_effort_for_any_model() -> None:
    params: Final = OpenAILikeChatConfig().get_supported_openai_params("any-self-hosted-model")

    assert params.count("reasoning_effort") == 1


def test_bedrock_runtime_chat_completions_keeps_its_own_per_model_answer() -> None:
    config: Final = AmazonBedrockRuntimeChatCompletionsConfig()

    assert "reasoning_effort" not in config.get_supported_openai_params("anthropic.claude-3-5-sonnet-20240620-v1:0")
    assert "reasoning_effort" in config.get_supported_openai_params("openai.gpt-oss-120b-1:0")
