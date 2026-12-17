"""`POST /user/update/batch`: one budget change, or a spend reset, for all users, users by email, or team members.

Port of the fork's bulk cost update endpoint (tracker ordinal 23). The user table is an in-memory fake that
applies the same where clauses Prisma would, so each test checks which users actually changed.
"""

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from pytest_mock import MockerFixture

from litellm.proxy._types import LiteLLM_UserTable, LiteLLMRoutes, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import _PROXY_ADMIN_VIEW_ONLY_BLOCKED_ROUTES
from litellm.proxy.management_endpoints.internal_user_endpoints import batch_update_user_budgets
from litellm.types.proxy.management_endpoints.internal_user_endpoints import BatchUpdateUserBudgetRequest

_ADMIN: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)


def _matches(user: LiteLLM_UserTable, where: Mapping[str, Mapping[str, list[str]]]) -> bool:
    def field_matches(field: str, condition: Mapping[str, list[str]]) -> bool:
        if field == "user_email":
            return user.user_email in condition["in"]
        if field == "user_id":
            return user.user_id in condition["in"]
        if field == "teams":
            return bool(set(user.teams) & set(condition["hasSome"]))
        raise AssertionError(f"unexpected where field {field}")

    return all(field_matches(field, condition) for field, condition in where.items())


class _UserTable:
    def __init__(self, users: list[LiteLLM_UserTable]) -> None:
        self.rows: dict[str, LiteLLM_UserTable] = {user.user_id: user for user in users}

    async def find_many(self, where: Mapping[str, Mapping[str, list[str]]]) -> list[LiteLLM_UserTable]:
        return [user for user in self.rows.values() if _matches(user, where)]

    async def update_many(self, data: Mapping[str, object], where: Mapping[str, Mapping[str, list[str]]]) -> int:
        hits: Final = [user for user in self.rows.values() if _matches(user, where)]
        for user in hits:
            self.rows[user.user_id] = user.model_copy(update=dict(data))
        return len(hits)


def _user(user_id: str, *, email: str | None = None, teams: tuple[str, ...] = (), spend: float = 7.0) -> LiteLLM_UserTable:
    return LiteLLM_UserTable(
        user_id=user_id, user_email=email or f"{user_id}@example.com", teams=list(teams), spend=spend, max_budget=1.0
    )


@pytest.fixture
def table() -> _UserTable:
    return _UserTable(
        [
            _user("ana", teams=("team-a",)),
            _user("ben", teams=("team-b",)),
            _user("cy", teams=("team-a", "team-c")),
            _user("dee"),
        ]
    )


@pytest.fixture
def counters(mocker: MockerFixture, table: _UserTable) -> list[str]:
    prisma_client: Final = mocker.MagicMock()

    @asynccontextmanager
    async def transaction() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(query_raw=mocker.AsyncMock(return_value=[]), litellm_usertable=table)

    prisma_client.tx = transaction
    mocker.patch(
        "litellm.proxy.proxy_server.prisma_client", prisma_client
    )  # test-quality-ok: substitute the database dependency
    mocker.patch(  # test-quality-ok: keep the Redis publication boundary offline
        "litellm.proxy.common_utils.cache_invalidation_pubsub.publish_cache_invalidation",
        new_callable=mocker.AsyncMock,
    )
    invalidated: Final[list[str]] = []

    async def record(counter_key: str) -> None:
        invalidated.append(counter_key)

    mocker.patch(  # test-quality-ok: observe the spend counter boundary
        "litellm.proxy.proxy_server.invalidate_spend_counter", side_effect=record
    )
    return invalidated


async def _batch(**body: object) -> object:
    return await batch_update_user_budgets(
        data=BatchUpdateUserBudgetRequest.model_validate(body), user_api_key_dict=_ADMIN, litellm_changed_by=None
    )


def _budgets(table: _UserTable) -> dict[str, float | None]:
    return {user_id: user.max_budget for user_id, user in table.rows.items()}


@pytest.mark.asyncio
async def test_all_users_get_the_budget_and_a_reset_time(table: _UserTable, counters: list[str]) -> None:
    response: Final = await _batch(target_type="all", budget_limit=100.0, budget_duration="30d")

    assert response.affected_rows == 4
    assert response.message == "Successfully updated budgets for 4 users"
    assert _budgets(table) == {"ana": 100.0, "ben": 100.0, "cy": 100.0, "dee": 100.0}
    assert all(user.budget_duration == "30d" and user.budget_reset_at is not None for user in table.rows.values())
    assert all(user.spend == 7.0 for user in table.rows.values())
    assert counters == []


@pytest.mark.asyncio
async def test_users_target_changes_only_the_named_emails(table: _UserTable, counters: list[str]) -> None:
    response: Final = await _batch(
        target_type="users", user_emails=["ben@example.com", "nobody@example.com"], budget_limit=50.0
    )

    assert response.affected_rows == 1
    assert _budgets(table) == {"ana": 1.0, "ben": 50.0, "cy": 1.0, "dee": 1.0}
    assert table.rows["ben"].budget_duration is None


@pytest.mark.asyncio
async def test_team_target_changes_members_of_any_listed_team(table: _UserTable, counters: list[str]) -> None:
    response: Final = await _batch(target_type="team", team_ids=["team-a", "team-c"], budget_limit=75.0)

    assert response.affected_rows == 2
    assert response.target_type == "team"
    assert _budgets(table) == {"ana": 75.0, "ben": 1.0, "cy": 75.0, "dee": 1.0}


@pytest.mark.asyncio
async def test_spend_reset_zeroes_spend_clears_counters_and_keeps_budgets(table: _UserTable, counters: list[str]) -> None:
    response: Final = await _batch(target_type="team", team_ids=["team-b"], reset_spend=True, budget_limit=999.0)

    assert response.affected_rows == 1
    assert response.message == "Successfully reset spend for 1 users"
    assert {user_id: user.spend for user_id, user in table.rows.items()} == {
        "ana": 7.0,
        "ben": 0.0,
        "cy": 7.0,
        "dee": 7.0,
    }
    assert _budgets(table) == {"ana": 1.0, "ben": 1.0, "cy": 1.0, "dee": 1.0}
    assert sorted(counters) == ["spend:committed:user:ben", "spend:user:ben"]


@pytest.mark.asyncio
async def test_all_users_is_not_capped_like_bulk_update(mocker: MockerFixture, counters: list[str]) -> None:
    many: Final = _UserTable([_user(f"user-{index}") for index in range(600)])
    mocker.patch(  # test-quality-ok: substitute the database dependency
        "litellm.proxy.proxy_server.prisma_client.tx",
        lambda: _over(many),
    )

    response: Final = await _batch(target_type="all", budget_limit=5.0)

    assert response.affected_rows == 600
    assert {user.max_budget for user in many.rows.values()} == {5.0}


@asynccontextmanager
async def _over(table: _UserTable) -> AsyncIterator[SimpleNamespace]:
    yield SimpleNamespace(query_raw=lambda *_args: _no_rows(), litellm_usertable=table)


async def _no_rows() -> list[object]:
    return []


@pytest.mark.asyncio
async def test_non_admin_is_refused_and_nothing_changes(table: _UserTable, counters: list[str]) -> None:
    with pytest.raises(HTTPException) as exc_info:
        _ = await batch_update_user_budgets(
            data=BatchUpdateUserBudgetRequest(target_type="all", budget_limit=0.0),
            user_api_key_dict=UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY),
            litellm_changed_by=None,
        )

    assert exc_info.value.status_code == 403
    assert _budgets(table) == {"ana": 1.0, "ben": 1.0, "cy": 1.0, "dee": 1.0}


@pytest.mark.asyncio
async def test_missing_database_is_a_500(mocker: MockerFixture) -> None:
    mocker.patch("litellm.proxy.proxy_server.prisma_client", None)  # test-quality-ok: no database configured

    with pytest.raises(HTTPException) as exc_info:
        _ = await _batch(target_type="all", budget_limit=1.0)

    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_an_invalid_duration_is_refused_before_any_write(table: _UserTable, counters: list[str]) -> None:
    with pytest.raises(HTTPException) as exc_info:
        _ = await _batch(target_type="all", budget_limit=3.0, budget_duration="every tuesday")

    assert exc_info.value.status_code == 400
    assert _budgets(table) == {"ana": 1.0, "ben": 1.0, "cy": 1.0, "dee": 1.0}


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"target_type": "all"}, "budget_limit is required"),
        ({"target_type": "users", "budget_limit": 1.0}, "user_emails is required"),
        ({"target_type": "users", "budget_limit": 1.0, "user_emails": []}, "user_emails is required"),
        ({"target_type": "team", "budget_limit": 1.0}, "team_ids is required"),
        ({"target_type": "all", "budget_limit": -1.0}, "greater than or equal to 0"),
        ({"target_type": "org", "budget_limit": 1.0}, "literal_error"),
    ],
)
def test_request_validation(body: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        _ = BatchUpdateUserBudgetRequest.model_validate(body)
    assert message in str(exc_info.value)


def test_route_is_a_management_write_blocked_for_view_only_admins() -> None:
    assert "/user/update/batch" in LiteLLMRoutes.management_routes.value
    assert "/user/update/batch" in _PROXY_ADMIN_VIEW_ONLY_BLOCKED_ROUTES
