"""A 500 never echoes the exception behind it (fork #308, CWE-209)."""

import logging
from typing import Final
from unittest.mock import patch

import pytest
from fastapi import Request

from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.common_utils.internal_error import internal_error
from litellm.proxy.management_endpoints.key_management_endpoints import list_keys

_RAW: Final = 'relation "LiteLLM_VerificationToken" does not exist at character 15 (host=10.0.0.7 user=litellm)'


def test_internal_error_answers_a_constant_and_logs_the_cause(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        error: Final = internal_error("Request failed: %s", RuntimeError(_RAW))
    assert (error.status_code, error.detail) == (500, "Internal server error")
    assert "LiteLLM_VerificationToken" in caplog.text


async def _list_keys_failing_with(failure: Exception) -> ProxyException:
    with (
        patch("litellm.proxy.proxy_server.prisma_client", object()),
        patch(
            "litellm.proxy.management_endpoints.key_management_endpoints._list_key_helper", side_effect=failure
        ),
        pytest.raises(ProxyException) as raised,
    ):
        await list_keys(
            Request(scope={"type": "http", "query_string": b""}),
            UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
            page=1,
            size=10,
            user_id=None,
            team_id=None,
            organization_id=None,
            key_hash=None,
            key_alias=None,
            return_full_object=False,
            include_team_keys=False,
            include_created_by_keys=False,
            sort_by=None,
            sort_order="desc",
            expand=None,
            status=None,
        )
    return raised.value


@pytest.mark.asyncio
async def test_list_keys_answers_an_unexpected_failure_without_its_text() -> None:
    error: Final = await _list_keys_failing_with(RuntimeError(_RAW))
    assert (error.code, error.message) == ("500", "Internal server error")
