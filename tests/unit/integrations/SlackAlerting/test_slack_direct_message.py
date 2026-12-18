import logging
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.integrations.SlackAlerting.slack_direct_message import (
    SLACK_API_BASE,
    SlackDirectMessenger,
    slack_bot_token,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from tests.unit.integrations.SlackAlerting.fake_slack import FakeSlack, install_fake_slack

_TOKEN: Final = "xoxb-test-token"


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


@pytest.fixture
def slack_refusals() -> frozenset[str]:
    """The Slack Web API methods the fake workspace answers with ok=false; parametrize to override."""
    return frozenset()


@pytest.fixture
def slack(respx_mock: respx.MockRouter, slack_refusals: frozenset[str]) -> FakeSlack:
    return install_fake_slack(respx_mock, failing_methods=slack_refusals)


def _messenger() -> SlackDirectMessenger:
    return SlackDirectMessenger(http=AsyncHTTPHandler(), token=_TOKEN)


@pytest.mark.asyncio
async def test_text_dm_lands_in_the_users_dm_channel(slack: FakeSlack) -> None:
    assert await _messenger().send_text("owner@example.com", "hello owner") is True

    assert slack.texts == [("D-U1", "hello owner")]
    assert slack.tokens == {f"Bearer {_TOKEN}"}


@pytest.mark.asyncio
async def test_text_dm_to_an_email_slack_does_not_know_reports_false_and_posts_nothing(slack: FakeSlack) -> None:
    assert await _messenger().send_text("stranger@example.com", "hello") is False

    assert slack.texts == []


@pytest.mark.parametrize(
    "slack_refusals", [frozenset({"conversations.open"}), frozenset({"chat.postMessage"})], ids=["open", "post"]
)
@pytest.mark.asyncio
async def test_text_dm_reports_false_when_a_slack_step_refuses(slack: FakeSlack) -> None:
    assert await _messenger().send_text("owner@example.com", "hello") is False

    assert slack.texts == []


@pytest.mark.parametrize("slack_refusals", [frozenset({"chat.postMessage"})])
@pytest.mark.asyncio
async def test_text_dm_logs_the_slack_error_with_its_details(
    slack: FakeSlack, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await _messenger().send_text("owner@example.com", "hello")

    assert "chat.postMessage failed: not_allowed (missing scope)" in caplog.text


@pytest.mark.asyncio
async def test_text_dm_reports_false_when_slack_is_unreachable(respx_mock: respx.MockRouter) -> None:
    respx_mock.get(f"{SLACK_API_BASE}/users.lookupByEmail").mock(side_effect=httpx.ConnectError("down"))

    assert await _messenger().send_text("owner@example.com", "hello") is False


@pytest.mark.asyncio
async def test_text_dm_reports_false_on_a_reply_that_is_not_slack_json(respx_mock: respx.MockRouter) -> None:
    respx_mock.get(f"{SLACK_API_BASE}/users.lookupByEmail").mock(return_value=httpx.Response(200, text="<html>"))

    assert await _messenger().send_text("owner@example.com", "hello") is False


@pytest.mark.asyncio
async def test_file_dm_uploads_the_bytes_and_shares_them_in_the_dm_with_the_message(slack: FakeSlack) -> None:
    payload: Final = b"-----BEGIN PGP MESSAGE-----\nabc\n-----END PGP MESSAGE-----\n"

    assert await _messenger().send_file("owner@example.com", "your key", "filename.gpg", payload) is True

    assert slack.uploads == [payload]
    assert slack.files == [
        {
            "files": [{"id": f"F-{len(payload)}", "title": "filename.gpg"}],
            "channel_id": "D-U1",
            "initial_comment": "your key",
        }
    ]
    assert slack.texts == []


@pytest.mark.parametrize(
    "slack_refusals",
    [
        frozenset({"users.lookupByEmail"}),
        frozenset({"files.getUploadURLExternal"}),
        frozenset({"files.completeUploadExternal"}),
    ],
    ids=["lookup", "ticket", "complete"],
)
@pytest.mark.asyncio
async def test_file_dm_reports_false_when_a_slack_step_refuses(slack: FakeSlack) -> None:
    assert await _messenger().send_file("owner@example.com", "your key", "filename.gpg", b"x") is False

    assert slack.files == []


@pytest.mark.asyncio
async def test_file_dm_reports_false_when_the_upload_ticket_has_no_url(respx_mock: respx.MockRouter) -> None:
    respx_mock.get(f"{SLACK_API_BASE}/users.lookupByEmail").mock(
        return_value=httpx.Response(200, json={"ok": True, "user": {"id": "U1"}})
    )
    respx_mock.post(f"{SLACK_API_BASE}/conversations.open").mock(
        return_value=httpx.Response(200, json={"ok": True, "channel": {"id": "D1"}})
    )
    respx_mock.post(f"{SLACK_API_BASE}/files.getUploadURLExternal").mock(
        return_value=httpx.Response(200, json={"ok": True, "file_id": "F1"})
    )
    complete: Final = respx_mock.post(f"{SLACK_API_BASE}/files.completeUploadExternal")

    assert await _messenger().send_file("owner@example.com", "your key", "filename.gpg", b"x") is False

    assert complete.call_count == 0


@pytest.mark.parametrize(
    ("web_api", "bot", "expected"),
    [
        ("xoxb-web", "xoxb-bot", "xoxb-web"),
        (None, "xoxb-bot", "xoxb-bot"),
        ("", "", None),
        (None, None, None),
    ],
)
def test_bot_token_prefers_the_web_api_variable(
    monkeypatch: pytest.MonkeyPatch, web_api: str | None, bot: str | None, expected: str | None
) -> None:
    for name, value in (("SLACK_WEB_API_TOKEN", web_api), ("SLACK_BOT_TOKEN", bot)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    assert slack_bot_token() == expected
