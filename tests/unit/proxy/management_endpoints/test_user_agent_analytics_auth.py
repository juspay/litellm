"""The user agent analytics handlers hold their proxy-wide aggregates to admins themselves (fork #306, #308).

Route allowlists and a key's allowed_routes can let a non-admin key reach these paths, so each handler must
refuse a non-admin before it queries anything, whatever the route gate allowed. The requests here go through
FastAPI with the route-level auth dependency resolved to the caller, which is the case a permissive route gate
produces."""

from collections.abc import Iterator
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints import user_agent_analytics_endpoints as analytics

_PROXY_WIDE_ONLY: Final = ("/tag/distinct", "/tag/user-agent/per-user-analytics")
_TEAM_SCOPED: Final = (
    "/tag/dau",
    "/tag/wau",
    "/tag/mau",
    "/tag/summary",
    "/user/analytics/leaderboard",
    "/user/dau",
    "/user/wau",
    "/user/mau",
)
# /tag/summary requires its date range, so a request without it would be refused with a 422 before the handler.
_REQUIRED_PARAMS: Final = {"/tag/summary": {"start_date": "2026-12-01", "end_date": "2026-12-07"}}
_TEAM_VIEW: Final = "litellm.proxy.spend_tracking.spend_management_endpoints._can_team_member_view_log"
_ROLES_WITHOUT_ANALYTICS: Final = (LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, None)


class _Caller:
    key: UserAPIKeyAuth = UserAPIKeyAuth(api_key="sk-x", user_id="u1")


@pytest.fixture
def caller() -> type[_Caller]:
    return _Caller


@pytest.fixture
def prisma() -> Iterator[MagicMock]:
    """A database every query of which is recorded and answers nothing, so a handler that got past its gate
    fails after querying, never before."""
    double: Final = MagicMock()
    double.db.query_raw = AsyncMock(return_value=[])
    for table in ("litellm_dailytagspend", "litellm_usertable", "litellm_verificationtoken"):
        getattr(double.db, table).find_many = AsyncMock(return_value=[])
    with patch("litellm.proxy.proxy_server.prisma_client", double):
        yield double


@pytest.fixture
def client(caller: type[_Caller]) -> TestClient:
    app: Final = FastAPI()
    app.include_router(analytics.router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller.key
    return TestClient(app, raise_server_exceptions=False)


def _queried(prisma: MagicMock) -> bool:
    return prisma.db.query_raw.await_count > 0 or any(
        getattr(prisma.db, table).find_many.await_count > 0
        for table in ("litellm_dailytagspend", "litellm_usertable", "litellm_verificationtoken")
    )


@pytest.mark.parametrize("path", _PROXY_WIDE_ONLY + _TEAM_SCOPED)
@pytest.mark.parametrize("role", _ROLES_WITHOUT_ANALYTICS)
def test_a_non_admin_without_a_team_is_refused_before_any_query(
    client: TestClient, caller: type[_Caller], prisma: MagicMock, path: str, role: LitellmUserRoles | None
) -> None:
    caller.key = UserAPIKeyAuth(api_key="sk-x", user_role=role, user_id="u1")
    assert client.get(path, params=_REQUIRED_PARAMS.get(path, {})).status_code == 403
    assert not _queried(prisma)


@pytest.mark.parametrize("path", _PROXY_WIDE_ONLY + _TEAM_SCOPED)
@pytest.mark.parametrize("role", [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY])
def test_admins_get_past_the_gate(
    client: TestClient, caller: type[_Caller], prisma: MagicMock, path: str, role: LitellmUserRoles
) -> None:
    caller.key = UserAPIKeyAuth(api_key="sk-x", user_role=role, user_id="u1")
    assert client.get(path, params=_REQUIRED_PARAMS.get(path, {})).status_code != 403
    assert _queried(prisma)


@pytest.mark.parametrize("path", _TEAM_SCOPED)
@pytest.mark.parametrize(("may_read_team", "allowed"), [(True, True), (False, False)])
def test_a_non_admin_naming_a_team_needs_that_teams_log_access(
    client: TestClient, caller: type[_Caller], prisma: MagicMock, path: str, may_read_team: bool, allowed: bool
) -> None:
    caller.key = UserAPIKeyAuth(api_key="sk-x", user_role=LitellmUserRoles.INTERNAL_USER, user_id="u1")
    team_view: Final = AsyncMock(return_value=may_read_team)
    with patch(_TEAM_VIEW, team_view):
        status: Final = client.get(path, params={**_REQUIRED_PARAMS.get(path, {}), "team_id": "team-9"}).status_code
    assert team_view.await_args is not None
    assert team_view.await_args.kwargs["team_id"] == "team-9"
    assert (status != 403, _queried(prisma)) == (allowed, allowed)


def test_a_team_named_without_a_database_is_a_500_not_an_open_door(client: TestClient, caller: type[_Caller]) -> None:
    caller.key = UserAPIKeyAuth(api_key="sk-x", user_role=LitellmUserRoles.INTERNAL_USER, user_id="u1")
    with patch("litellm.proxy.proxy_server.prisma_client", None):
        assert client.get("/tag/dau", params={"team_id": "team-9"}).status_code == 500
