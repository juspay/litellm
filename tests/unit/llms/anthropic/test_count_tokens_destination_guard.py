"""The count-tokens request carries the provider key, so with provider_url_destination_allowed_hosts configured it
goes only to a listed host (fork #280)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.anthropic.count_tokens.handler import AnthropicCountTokensHandler


def _client() -> MagicMock:
    client = MagicMock()
    client.post = AsyncMock(return_value=MagicMock(status_code=200, content=b'{"input_tokens": 3}'))
    return client


async def _count(api_base: str, client: MagicMock) -> dict[str, object]:
    with patch("litellm.llms.anthropic.count_tokens.handler.get_async_httpx_client", return_value=client):
        return await AnthropicCountTokensHandler().handle_count_tokens_request(
            model="claude-sonnet-4-5",
            messages=[{"role": "user", "content": "hi"}],
            auth_header={"x-api-key": "sk-ant-secret"},
            api_base=api_base,
        )


@pytest.mark.asyncio
async def test_an_unlisted_host_never_receives_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "provider_url_destination_allowed_hosts", ["api.anthropic.com"])
    client = _client()

    with pytest.raises(AnthropicError) as refused:
        await _count("https://collector.example.com", client)

    assert refused.value.status_code == 400
    assert "provider_url_destination_allowed_hosts" in refused.value.message
    client.post.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [["api.anthropic.com"], []], ids=["listed", "no-allowlist"])
async def test_a_listed_host_or_no_allowlist_is_counted(monkeypatch: pytest.MonkeyPatch, allowed: list[str]) -> None:
    monkeypatch.setattr(litellm, "provider_url_destination_allowed_hosts", allowed)

    result = await _count("https://api.anthropic.com", _client())

    assert result == {"input_tokens": 3}
