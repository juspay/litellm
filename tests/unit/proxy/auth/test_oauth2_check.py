import hashlib
import json
import logging
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.proxy._types import LitellmUserRoles
from litellm.proxy.auth.oauth2_check import Oauth2Handler


@pytest.fixture
def _oauth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True, raising=False)
    monkeypatch.setenv("OAUTH_TOKEN_INFO_ENDPOINT", "https://idp.example.test/introspect")
    monkeypatch.setenv("OAUTH_CLIENT_ID", "test-client")
    monkeypatch.setenv("OAUTH_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("OAUTH_USER_ID_FIELD_NAME", "subject")
    monkeypatch.setenv("OAUTH_USER_ROLE_FIELD_NAME", "permission")
    monkeypatch.setenv("OAUTH_USER_TEAM_ID_FIELD_NAME", "workspace")


@pytest.mark.asyncio
async def test_debug_log_redacts_oauth2_token_and_introspection_claims(
    _oauth_env: None, caplog: pytest.LogCaptureFixture
):
    token: Final = "opaque-test-token-value"
    expected_fingerprint: Final = hashlib.sha256(token.encode("utf-8", "ignore")).hexdigest()[:12]
    payload: Final = {
        "active": True,
        "subject": "sensitive-sub-id",
        "permission": "internal_user",
        "workspace": "private-team-marker",
    }
    response: Final = MagicMock()
    response.raise_for_status = MagicMock()
    response.json = MagicMock(return_value=payload)
    client: Final = MagicMock()
    client.post = AsyncMock(return_value=response)

    with patch("litellm.proxy.auth.oauth2_check.get_async_httpx_client", return_value=client):
        with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
            result: Final = await Oauth2Handler.check_oauth2_token(token=token)

    assert result.user_id == "sensitive-sub-id"
    assert result.user_role == LitellmUserRoles.INTERNAL_USER
    assert result.team_id == "private-team-marker"
    assert expected_fingerprint in caplog.text
    assert token not in caplog.text
    assert json.dumps(payload) not in caplog.text
    assert "sensitive-sub-id" not in caplog.text
    assert "private-team-marker" not in caplog.text
    assert "active=True" in caplog.text
    assert "['active', 'permission', 'subject', 'workspace']" in caplog.text
