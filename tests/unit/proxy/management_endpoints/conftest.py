"""Fixtures shared by the management endpoint tests."""

from collections.abc import Mapping
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.caching import DualCache
from litellm.proxy import proxy_server
from litellm.proxy.utils import ProxyLogging
from litellm.types.integrations.slack_alerting import AlertType
from tests.unit.integrations.SlackAlerting.fake_slack import FakeSlack, install_fake_slack

SERVICE_ACCOUNT_WEBHOOK: Final = "https://hooks.slack.example/services/service-accounts"
SLACK_REQUESTER: Final = "requester@example.com"
SLACK_OWNER_A: Final = "owner-a@example.com"
SLACK_OWNER_B: Final = "owner-b@example.com"


@pytest.fixture
def slack_users() -> Mapping[str, str]:
    """Who is on Slack, by email; parametrize to override."""
    return {SLACK_REQUESTER: "UR", SLACK_OWNER_A: "UA", SLACK_OWNER_B: "UB"}


@pytest.fixture
def slack_refusals() -> frozenset[str]:
    """The Slack Web API methods the fake workspace answers with ok=false; parametrize to override."""
    return frozenset()


@pytest.fixture
async def slack(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    slack_users: Mapping[str, str],
    slack_refusals: frozenset[str],
) -> FakeSlack:
    """A Slack workspace reachable by bot token, plus the service-account alert channel as the webhook fallback."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("SLACK_WEBHOOK_URL", SERVICE_ACCOUNT_WEBHOOK)
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.update_values(
        alerting=["slack"], alerting_threshold=300, redis_cache=None, alert_types=[AlertType.service_account_request]
    )
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    return install_fake_slack(respx_mock, users=slack_users, failing_methods=slack_refusals)
