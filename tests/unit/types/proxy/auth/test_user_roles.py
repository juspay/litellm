from typing import Final

import pytest

from litellm.proxy._types import LiteLLM_UserTable, UserAPIKeyAuth
from litellm.proxy.management_endpoints.types import LITELLM_USER_ROLE_HIERARCHY
from litellm.proxy.management_endpoints.ui_sso import determine_role_from_groups
from litellm.types.proxy.auth.user_roles import INTERNAL_USER_ROLES, INTERNAL_USER_VIEW_ONLY_ROLES, LitellmUserRoles
from litellm.types.proxy.management_endpoints.ui_sso import RoleMappings
from litellm.types.proxy.management_endpoints.user_requests import NewUserRequest

FORK_ROLE: Final = "internal_user__view_team_admin"


def test_users_the_fork_gave_its_view_team_admin_role_still_load() -> None:
    assert UserAPIKeyAuth(user_id="u", user_role=FORK_ROLE).user_role is LitellmUserRoles.INTERNAL_USER_VIEW_TEAM_ADMIN
    assert LiteLLM_UserTable(user_id="u", user_role=FORK_ROLE).user_role == FORK_ROLE
    assert NewUserRequest(user_role=FORK_ROLE).user_role is LitellmUserRoles.INTERNAL_USER_VIEW_TEAM_ADMIN


def test_the_view_team_admin_role_is_an_internal_view_only_role() -> None:
    role: Final = LitellmUserRoles.INTERNAL_USER_VIEW_TEAM_ADMIN

    assert role.is_internal_user_role
    assert role.value in INTERNAL_USER_ROLES
    assert role.value in INTERNAL_USER_VIEW_ONLY_ROLES
    assert role.description == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.description
    assert role.ui_label == "Internal User View Team Admin"


@pytest.mark.parametrize(
    "role", [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER]
)
def test_only_the_view_only_internal_roles_count_as_view_only(role: LitellmUserRoles) -> None:
    assert role.value not in INTERNAL_USER_VIEW_ONLY_ROLES


def test_an_sso_group_mapped_to_the_view_team_admin_role_grants_it_below_every_other_role() -> None:
    mappings: Final = RoleMappings(
        provider="generic",
        group_claim="groups",
        roles={LitellmUserRoles.INTERNAL_USER_VIEW_TEAM_ADMIN: ["viewers"], LitellmUserRoles.INTERNAL_USER: ["staff"]},
    )

    assert determine_role_from_groups(["viewers"], mappings) is LitellmUserRoles.INTERNAL_USER_VIEW_TEAM_ADMIN
    assert determine_role_from_groups(["viewers", "staff"], mappings) is LitellmUserRoles.INTERNAL_USER
    assert LITELLM_USER_ROLE_HIERARCHY[-1] is LitellmUserRoles.INTERNAL_USER_VIEW_TEAM_ADMIN
