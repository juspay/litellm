"""
Regression tests for the user agent analytics authorization gate
(echo-scan 113714): the /tag/* and /user/* analytics handlers must not
serve proxy-wide or cross-team aggregates to non-admin callers, regardless
of how the route gates were configured.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth


def _viewer_auth(role, user_id="user_1", team_id=None):
    return UserAPIKeyAuth(user_role=role, user_id=user_id, team_id=team_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [
        LitellmUserRoles.PROXY_ADMIN,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    ],
)
async def test_analytics_guard_admin_roles_pass(role):
    from litellm.proxy.management_endpoints.user_agent_analytics_endpoints import (
        _assert_caller_can_view_analytics,
    )

    await _assert_caller_can_view_analytics(
        user_api_key_dict=_viewer_auth(role),
        team_id=None,
    )
    await _assert_caller_can_view_analytics(
        user_api_key_dict=_viewer_auth(role),
        team_id="any-team",
    )


@pytest.mark.asyncio
async def test_analytics_guard_rejects_internal_user_without_team():
    from litellm.proxy.management_endpoints.user_agent_analytics_endpoints import (
        _assert_caller_can_view_analytics,
    )

    with pytest.raises(HTTPException) as exc_info:
        await _assert_caller_can_view_analytics(
            user_api_key_dict=_viewer_auth(LitellmUserRoles.INTERNAL_USER),
            team_id=None,
        )
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_analytics_guard_team_member_passes():
    from litellm.proxy.management_endpoints.user_agent_analytics_endpoints import (
        _assert_caller_can_view_analytics,
    )

    async def fake_team_view(prisma_client, user_api_key_dict, team_id):
        return True

    with (
        patch(
            "litellm.proxy.spend_tracking.spend_management_endpoints._can_team_member_view_log",
            fake_team_view,
        ),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
    ):
        await _assert_caller_can_view_analytics(
            user_api_key_dict=_viewer_auth(LitellmUserRoles.INTERNAL_USER, team_id="team_9"),
            team_id="team_9",
        )


@pytest.mark.asyncio
async def test_analytics_guard_non_member_team_denied():
    from litellm.proxy.management_endpoints.user_agent_analytics_endpoints import (
        _assert_caller_can_view_analytics,
    )

    async def fake_team_view(prisma_client, user_api_key_dict, team_id):
        return False

    with (
        patch(
            "litellm.proxy.spend_tracking.spend_management_endpoints._can_team_member_view_log",
            fake_team_view,
        ),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await _assert_caller_can_view_analytics(
                user_api_key_dict=_viewer_auth(LitellmUserRoles.INTERNAL_USER),
                team_id="team_9",
            )
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_dau_handler_rejects_non_admin_before_query():
    """The handler must 403 before any DB query runs for a non-admin."""
    from litellm.proxy.management_endpoints import user_agent_analytics_endpoints as uaa

    queries = []

    async def fail_query(*args, **kwargs):
        queries.append(args)
        return []

    mock_prisma = MagicMock()
    mock_prisma.db.query_raw = fail_query

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", None),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await uaa.get_daily_active_users(
                start_date="2026-12-01",
                end_date="2026-12-02",
                team_id=None,
                tag_filter=None,
                tag_filters=None,
                custom_llm_provider=None,
                user_api_key_dict=_viewer_auth(LitellmUserRoles.INTERNAL_USER),
            )
    assert exc_info.value.status_code == 403
    assert queries == []


@pytest.mark.asyncio
async def test_leaderboard_handler_rejects_non_admin_before_query():
    """The leaderboard guard was dead code (indented after the DB-connected
    raise), so /user/analytics/leaderboard served the full user directory to
    non-admin callers. It must 403 before any DB query runs."""
    from litellm.proxy.management_endpoints import user_agent_analytics_endpoints as uaa

    queries = []

    async def fail_query(*args, **kwargs):
        queries.append(args)
        return []

    mock_prisma = MagicMock()
    mock_prisma.db.query_raw = fail_query

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", None),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await uaa.get_user_leaderboard(
                start_date="2026-12-01",
                end_date="2026-12-02",
                custom_llm_provider=None,
                team_id=None,
                user_api_key_dict=_viewer_auth(LitellmUserRoles.INTERNAL_USER),
            )
    assert exc_info.value.status_code == 403
    assert queries == []
