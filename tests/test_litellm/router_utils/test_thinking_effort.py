import copy
import json

import httpx
import pytest

import litellm
from litellm.router_utils.thinking_effort import (
    EffortPolicy,
    RemoveEffort,
    SendEffort,
    ThinkingOff,
    apply_thinking_effort,
    config_policy_errors,
    is_self_hosted,
    policy_error,
    requires_effort_options,
    resolve_effort,
)

GRADED = EffortPolicy(("low", "high"), "high")


def _deployment(options=None, default=None, model="hosted_vllm/m", **model_info):
    effort = {} if options is None else {"thinking_effort_options": options, "default_thinking_effort": default}
    return {
        "model_name": "m",
        "litellm_params": {"model": model, "api_base": "http://gpu:8000/v1"},
        "model_info": {"id": "1", **effort, **model_info},
    }


def _apply(kwargs, deployment, surface="chat"):
    result = {"metadata": {}, **copy.deepcopy(kwargs)}
    apply_thinking_effort(kwargs=result, deployment=deployment, surface=surface)
    return result


@pytest.mark.parametrize(
    "requested, policy, expected",
    [
        ("low", GRADED, SendEffort("low")),
        ("max", GRADED, SendEffort("high")),
        ("none", GRADED, ThinkingOff(graded=False)),
        ("none", EffortPolicy(("none", "high"), "high"), ThinkingOff(graded=True)),
        ("max", EffortPolicy(("none", "high"), "none"), ThinkingOff(graded=True)),
        ("high", EffortPolicy((), None), RemoveEffort()),
        ("none", EffortPolicy((), None), RemoveEffort()),
        ("max", EffortPolicy(("low",), "bogus"), RemoveEffort()),
    ],
)
def test_resolve_effort(requested, policy, expected):
    assert resolve_effort(requested, policy) == expected


@pytest.mark.parametrize(
    "policy, fragment",
    [
        (EffortPolicy((), None), None),
        (GRADED, None),
        (EffortPolicy(("low",), None), "is required"),
        (EffortPolicy(("low",), "max"), "must be one of"),
        (EffortPolicy(("low", "low"), "low"), "duplicate"),
        (EffortPolicy(("low\r\nx: y",), "low\r\nx: y"), "invalid"),
    ],
)
def test_policy_error(policy, fragment):
    error = policy_error(policy)
    assert (error is None) if fragment is None else (fragment in error)


@pytest.mark.parametrize(
    "params, expected",
    [
        ({"model": "hosted_vllm/glm"}, True),
        ({"model": "openai/glm", "api_base": "https://10.0.0.1/v1"}, True),
        ({"model": "glm", "custom_llm_provider": "openai", "api_base": "http://gpu/v1"}, True),
        ({"model": "openai/gpt-5"}, False),
        ({"model": "openai/gpt-5", "api_base": "https://eu.api.openai.com/v1"}, False),
        ({"model": "openai/x", "api_base": "https://api.openai.com.evil.example/v1"}, True),
        ({"model": "moonshot/kimi", "api_base": "http://gpu/v1"}, True),
        ({"model": "moonshot/kimi"}, False),
        ({"model": "anthropic/claude", "api_base": "http://proxy"}, False),
    ],
)
def test_is_self_hosted(params, expected):
    assert is_self_hosted(params) is expected


@pytest.mark.parametrize(
    "model, mode, expected",
    [
        ("hosted_vllm/glm", None, True),
        ("hosted_vllm/glm", "chat", True),
        ("hosted_vllm/bge", "embedding", False),
        ("hosted_vllm/whisper", "audio_transcription", False),
        ("hosted_vllm/*", None, False),
        ("anthropic/claude", "chat", False),
    ],
)
def test_requires_effort_options(model, mode, expected):
    assert requires_effort_options({"model": model}, {"mode": mode}) is expected


def test_chat_supported_value_reaches_both_channels():
    result = _apply({"reasoning_effort": "low"}, _deployment(["low", "high"], "high"))
    assert result["reasoning_effort"] == "low"
    assert result["chat_template_kwargs"] == {"enable_thinking": True, "thinking": True, "reasoning_effort": "low"}
    assert result["metadata"]["litellm_thinking_effort"] == {"requested": "low", "applied": "low"}


def test_chat_none_turns_thinking_off_and_never_uses_default():
    result = _apply({"reasoning_effort": "none"}, _deployment(["low", "high"], "high"))
    assert "reasoning_effort" not in result
    assert result["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}
    assert result["metadata"]["litellm_thinking_effort"]["applied"] == "none"


@pytest.mark.parametrize("requested", ["high", "none"])
def test_chat_non_thinking_model_gets_no_effort_fields(requested):
    result = _apply({"reasoning_effort": requested}, _deployment([]))
    assert "reasoning_effort" not in result
    assert "chat_template_kwargs" not in result


def test_client_template_kwargs_win():
    result = _apply(
        {"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False, "x": 1}},
        _deployment(["low", "high"], "high"),
    )
    assert result["chat_template_kwargs"] == {
        "enable_thinking": False,
        "x": 1,
        "thinking": True,
        "reasoning_effort": "high",
    }


def test_no_effort_requested_changes_nothing():
    result = _apply({"temperature": 1}, _deployment(["low", "high"], "high"))
    assert result == {"temperature": 1, "metadata": {}}


def test_dict_effort_keeps_its_other_fields():
    result = _apply({"reasoning_effort": {"effort": "max", "summary": "auto"}}, _deployment(["low", "high"], "high"))
    assert result["reasoning_effort"] == {"effort": "high", "summary": "auto"}


def test_unconfigured_proxy_request_keeps_previous_behaviour():
    proxy = {"proxy_server_request": {"url": "x"}}
    result = _apply({**proxy, "reasoning_effort": "max"}, _deployment())
    assert result["reasoning_effort"] == "max"
    assert result["chat_template_kwargs"] == {"enable_thinking": True, "thinking": True, "reasoning_effort": "max"}

    dropped = _apply({**proxy, "reasoning_effort": "xhigh"}, _deployment())
    assert "reasoning_effort" not in dropped
    assert "chat_template_kwargs" not in dropped


def test_unconfigured_sdk_request_is_untouched():
    result = _apply({"reasoning_effort": "xhigh"}, _deployment())
    assert result["reasoning_effort"] == "xhigh"
    assert "chat_template_kwargs" not in result


def test_cloud_model_never_gets_template_kwargs():
    result = _apply({"reasoning_effort": "max"}, _deployment(["low", "high"], "high", model="anthropic/claude"))
    assert result["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in result


@pytest.mark.parametrize(
    "body, effort",
    [
        ({"thinking": {"type": "adaptive"}, "output_config": {"effort": "low", "format": {"a": 1}}}, "low"),
        ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "low"),
        ({"thinking": {"type": "adaptive"}, "reasoning_effort": "low"}, "high"),
    ],
)
def test_messages_effort_is_translated(body, effort):
    result = _apply(body, _deployment(["low", "high"], "high"), "messages")
    assert result["reasoning_effort"] == effort
    assert result["chat_template_kwargs"]["reasoning_effort"] == effort
    assert "thinking" not in result
    assert result.get("output_config") == ({"format": {"a": 1}} if "output_config" in body else None)


def test_messages_disabled_thinking_is_off_even_with_global_default():
    result = _apply(
        {"thinking": {"type": "disabled"}, "reasoning_effort": "high"}, _deployment(["low", "high"], "high"), "messages"
    )
    assert result["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}


def test_messages_passthrough_deployment_keeps_anthropic_shape():
    deployment = _deployment(["low", "high"], "high", supported_endpoints=["/v1/messages"])
    result = _apply({"output_config": {"effort": "max"}}, deployment, "messages")
    assert result["output_config"] == {"effort": "high"}
    assert "reasoning_effort" not in result
    off = _apply({"reasoning_effort": "none"}, deployment, "messages")
    assert off["thinking"] == {"type": "disabled"}


def test_responses_effort():
    deployment = _deployment(["low", "high"], "high")
    result = _apply(
        {"reasoning": {"effort": "max", "summary": "auto"}, "extra_body": {"top_k": 1}}, deployment, "responses"
    )
    assert result["reasoning"] == {"effort": "high", "summary": "auto"}
    assert result["extra_body"]["top_k"] == 1
    assert result["extra_body"]["chat_template_kwargs"]["reasoning_effort"] == "high"

    off = _apply({"reasoning": {"effort": "none"}}, deployment, "responses")
    assert "reasoning" not in off
    assert off["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}

    removed = _apply({"reasoning": {"effort": "low"}}, _deployment([]), "responses")
    assert "reasoning" not in removed and "extra_body" not in removed


@pytest.mark.parametrize(
    "options, surface, body, applied",
    [
        (["low", "high"], "chat", {"reasoning_effort": "none"}, "unsupported"),
        (["low", "high"], "responses", {"reasoning": {"effort": "none"}}, "unsupported"),
        (["low", "high"], "responses", {"thinking": {"type": "disabled"}}, "unsupported"),
        (["low", "high"], "chat", {"thinking": {"type": "disabled"}}, "none"),
        (["low", "high"], "messages", {"thinking": {"type": "disabled"}}, "none"),
        (["none", "high"], "chat", {"reasoning_effort": "none"}, "none"),
        (["none", "high"], "responses", {"reasoning": {"effort": "none"}}, "none"),
    ],
)
def test_cloud_none_is_reported_only_when_the_model_was_told(options, surface, body, applied):
    result = _apply(body, _deployment(options, "high", model="openrouter/m"), surface)
    assert result["metadata"]["litellm_thinking_effort"] == {"requested": "none", "applied": applied}


BUDGET = {"type": "enabled", "budget_tokens": 2000}


@pytest.mark.parametrize(
    "surface, body, expected, applied",
    [
        ("chat", {"reasoning_effort": "max"}, {"reasoning_effort": "high", "thinking": BUDGET}, "high"),
        ("chat", {"reasoning_effort": "low"}, {"reasoning_effort": "low", "thinking": BUDGET}, "low"),
        ("chat", {"reasoning_effort": "none"}, {}, "unsupported"),
        ("messages", {"output_config": {"effort": "max"}}, {"output_config": {"effort": "high"}, "thinking": BUDGET}, "high"),
        ("messages", {"output_config": {"effort": "none"}}, {"thinking": {"type": "disabled"}}, "none"),
    ],
)
def test_cloud_budget_is_kept_but_the_effort_is_still_checked(surface, body, expected, applied):
    result = _apply({**body, "thinking": BUDGET}, _deployment(["low", "high"], "high", model="anthropic/m"), surface)
    assert result.pop("metadata")["litellm_thinking_effort"]["applied"] == applied
    assert result == expected


@pytest.mark.parametrize("surface", ["chat", "messages"])
def test_cloud_budget_alone_is_untouched(surface):
    result = _apply({"thinking": BUDGET}, _deployment(["low", "high"], "high", model="anthropic/m"), surface)
    assert result == {"metadata": {}, "thinking": BUDGET}


def test_self_hosted_none_is_always_reported_as_none():
    result = _apply({"reasoning_effort": "none"}, _deployment(["low", "high"], "high"))
    assert result["metadata"]["litellm_thinking_effort"]["applied"] == "none"


def test_config_policy_errors():
    ok = _deployment(["low", "high"], "high")
    reordered = _deployment(["high", "low"], "high")
    assert config_policy_errors([ok, reordered]) == ()
    assert "different" in config_policy_errors([ok, _deployment(["low"], "low")])[0]
    assert "different" in config_policy_errors([ok, _deployment()])[0]
    assert "must be one of" in config_policy_errors([_deployment(["low"], "max")])[0]


def _router_model(name, options, default):
    return {
        "model_name": name,
        "litellm_params": {"model": f"hosted_vllm/{name}", "api_base": f"http://{name}.test/v1", "api_key": "k"},
        "model_info": {"id": name, "thinking_effort_options": options, "default_thinking_effort": default},
    }


@pytest.fixture
def wire(respx_mock, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    sent = []

    def reply(request):
        body = json.loads(request.content)
        sent.append(body)
        if body["model"] != "d":
            return httpx.Response(500, json={"error": {"message": "down"}})
        message = {"role": "assistant", "content": "ok"}
        return httpx.Response(
            200,
            json={
                "id": "1",
                "object": "chat.completion",
                "created": 1,
                "model": "d",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    respx_mock.post(url__regex=r"http://[abcd]\.test/v1/chat/completions").mock(side_effect=reply)
    yield sent
    litellm.in_memory_llm_clients_cache.flush_cache()


def _efforts(sent):
    return [
        (body["model"], body.get("reasoning_effort"), body.get("chat_template_kwargs", {}).get("reasoning_effort"))
        for body in sent
    ]


FALLBACK_MODELS = [
    _router_model("a", ["high", "max"], "max"),
    _router_model("b", ["low", "high"], "high"),
    _router_model("c", [], None),
    _router_model("d", ["low", "max"], "low"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "messages"])
async def test_each_fallback_resolves_the_original_effort(wire, endpoint):
    router = litellm.Router(model_list=FALLBACK_MODELS, fallbacks=[{"a": ["b", "c", "d"]}], num_retries=0)
    client_flags = {"custom": 1}
    messages = [{"role": "user", "content": "hi"}]
    if endpoint == "chat":
        await router.acompletion(
            model="a", messages=messages, reasoning_effort="max", chat_template_kwargs=client_flags
        )
    else:
        await router.aanthropic_messages(
            model="a",
            messages=messages,
            max_tokens=10,
            thinking={"type": "adaptive"},
            output_config={"effort": "max"},
            chat_template_kwargs=client_flags,
        )

    assert _efforts(wire) == [("a", "max", "max"), ("b", "high", "high"), ("c", None, None), ("d", "max", "max")]
    assert client_flags == {"custom": 1}
    assert wire[2]["chat_template_kwargs"] == {"custom": 1}


@pytest.mark.asyncio
async def test_none_stays_off_on_every_attempt(wire):
    router = litellm.Router(model_list=FALLBACK_MODELS, fallbacks=[{"a": ["b", "d"]}], num_retries=1, retry_after=0)
    await router.acompletion(model="a", messages=[{"role": "user", "content": "hi"}], reasoning_effort="none")
    assert len(wire) >= 3
    assert all(body["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False} for body in wire)
    assert all("reasoning_effort" not in body for body in wire)
