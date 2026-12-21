from typing import Final
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.proxy_server import app


def test_team_update_preserves_unlicensed_passthrough_grants() -> None:
    existing_team: Final = LiteLLM_TeamTable(
        team_id="team-123",
        organization_id=None,
        members_with_roles=[],
        metadata={},
    )
    updated_team: Final = existing_team.model_copy(
        update={
            "metadata": {
                "cost_center": "eng",
                "allowed_passthrough_routes": ["/custom-provider"],
            }
        }
    )
    admin: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="proxy-admin",
        models=[],
    )
    app.dependency_overrides[user_api_key_auth] = lambda: admin
    try:
        with (
            patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
            patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
            patch(
                "litellm.proxy.management_endpoints.team_endpoints.sync_team_access_group_membership",
                new_callable=AsyncMock,
            ),
            patch("litellm.proxy.proxy_server.premium_user", False),
        ):
            mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
            mock_prisma.db.litellm_teamtable.update = AsyncMock(return_value=updated_team)
            mock_prisma.jsonify_team_object = lambda db_data: db_data
            mock_cache.async_get_cache = AsyncMock(return_value=None)
            mock_cache.async_set_cache = AsyncMock()

            response: Final = TestClient(app, raise_server_exceptions=False).post(
                "/team/update",
                json={
                    "team_id": "team-123",
                    "metadata": {"cost_center": "eng"},
                    "allowed_passthrough_routes": ["/custom-provider"],
                },
            )
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert mock_prisma.db.litellm_teamtable.update.await_args.kwargs["data"]["metadata"] == {
        "cost_center": "eng",
        "allowed_passthrough_routes": ["/custom-provider"],
    }
