from datetime import datetime
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints.user_agent_analytics_endpoints import (
    ActiveUsersAnalyticsResponse,
    DistinctTagResponse,
    DistinctTagsResponse,
    TagActiveUsersResponse,
    UserActiveUsersItem,
    LeaderboardUser,
    LeaderboardResponse,
    get_daily_active_users,
    get_monthly_active_users,
    get_tag_summary,
    get_user_count_daily_active_users,
    get_user_count_monthly_active_users,
    get_user_count_weekly_active_users,
    get_distinct_user_agent_tags,
    get_user_leaderboard,
)

# These handlers hold their aggregates to admins (see test_user_agent_analytics_auth.py); the tests here cover
# what an admin gets back.
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)


def _prisma_returning(rows: list[dict[str, object]]) -> SimpleNamespace:
    return SimpleNamespace(db=SimpleNamespace(query_raw=AsyncMock(return_value=rows)))


@pytest.mark.asyncio
async def test_distinct_user_agent_tags_are_read_from_the_raw_query_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([{"tag": "User-Agent:curl", "usage_count": 7}, {"tag": "prod", "usage_count": 2}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_distinct_user_agent_tags(user_api_key_dict=_ADMIN)

    assert response == DistinctTagsResponse(
        results=[DistinctTagResponse(tag="User-Agent:curl"), DistinctTagResponse(tag="prod")]
    )
    assert len(prisma.db.query_raw.await_args.args) == 1


@pytest.mark.asyncio
async def test_daily_active_users_forwards_each_tag_filter_as_a_query_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([{"tag": "User-Agent:curl", "active_users": 3, "date": "2026-08-01"}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_daily_active_users(
        tag_filter=None,
        tag_filters=["User-Agent:curl", "prod"],
        user_api_key_dict=_ADMIN,
    )

    assert response == ActiveUsersAnalyticsResponse(
        results=[TagActiveUsersResponse(tag="User-Agent:curl", active_users=3, date="2026-08-01")]
    )
    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["User-Agent:curl", "prod"]
    assert "dts.tag = $3 OR dts.tag = $4" in sql_query


def _prisma_for_leaderboard(
    api_key_rows: list[dict[str, object]],
    token_rows: list[object],
    user_rows: list[object],
) -> SimpleNamespace:
    return SimpleNamespace(
        db=SimpleNamespace(
            query_raw=AsyncMock(return_value=api_key_rows),
            litellm_verificationtoken=SimpleNamespace(find_many=AsyncMock(return_value=token_rows)),
            litellm_usertable=SimpleNamespace(find_many=AsyncMock(return_value=user_rows)),
        )
    )


@pytest.mark.asyncio
async def test_leaderboard_sums_every_key_a_user_owns_before_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_for_leaderboard(
        api_key_rows=[
            {"api_key": "key-a", "request_count": 3},
            {"api_key": "key-b", "request_count": 5},
            {"api_key": "key-c", "request_count": 4},
        ],
        token_rows=[
            SimpleNamespace(token="key-a", user_id="user-1"),
            SimpleNamespace(token="key-b", user_id="user-1"),
            SimpleNamespace(token="key-c", user_id="user-2"),
        ],
        user_rows=[
            SimpleNamespace(user_id="user-1", user_email="one@example.com"),
            SimpleNamespace(user_id="user-2", user_email=None),
        ],
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_user_leaderboard(
        user_api_key_dict=_ADMIN, start_date="2026-01-01", end_date="2026-01-07", custom_llm_provider=None
    )

    assert response.results == [
        LeaderboardUser(user_id="user-1", user_email="one@example.com", request_count=8),
        LeaderboardUser(user_id="user-2", user_email=None, request_count=4),
    ]
    assert response.total_count == 2


@pytest.mark.asyncio
async def test_leaderboard_returns_every_user_so_the_dashboard_can_paginate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_for_leaderboard(
        api_key_rows=[
            {"api_key": "key-a", "request_count": 1},
            {"api_key": "key-b", "request_count": 9},
            {"api_key": "key-c", "request_count": 5},
        ],
        token_rows=[
            SimpleNamespace(token="key-a", user_id="user-a"),
            SimpleNamespace(token="key-b", user_id="user-b"),
            SimpleNamespace(token="key-c", user_id="user-c"),
        ],
        user_rows=[],
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_user_leaderboard(
        user_api_key_dict=_ADMIN, start_date="2026-01-01", end_date="2026-01-07", custom_llm_provider=None
    )

    assert [entry.user_id for entry in response.results] == ["user-b", "user-c", "user-a"]
    assert response.total_count == 3


@pytest.mark.asyncio
async def test_leaderboard_bounds_the_window_by_the_requested_calendar_days(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_for_leaderboard(api_key_rows=[], token_rows=[], user_rows=[])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_user_leaderboard(
        user_api_key_dict=_ADMIN, start_date="2026-01-01", end_date="2026-01-07", custom_llm_provider=None
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    # The end date is inclusive to the caller, so the query excludes the day after it.
    assert params == ["2026-01-01", "2026-01-08"]
    assert "dts.date >= $1 AND dts.date < $2" in sql_query


@pytest.mark.asyncio
async def test_leaderboard_narrows_the_spend_query_to_one_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_for_leaderboard(api_key_rows=[], token_rows=[], user_rows=[])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_user_leaderboard(
        user_api_key_dict=_ADMIN, start_date="2026-01-01", end_date="2026-01-07", custom_llm_provider="hosted_vllm"
    )
    sql_query, *params = prisma.db.query_raw.await_args.args
    assert "dts.custom_llm_provider = $3" in sql_query
    assert params == ["2026-01-01", "2026-01-08", "hosted_vllm"]

    await get_user_leaderboard(
        user_api_key_dict=_ADMIN, start_date="2026-01-01", end_date="2026-01-07", custom_llm_provider=None
    )
    sql_query, *params = prisma.db.query_raw.await_args.args
    assert "custom_llm_provider" not in sql_query
    assert params == ["2026-01-01", "2026-01-08"]


@pytest.mark.asyncio
async def test_leaderboard_rejects_an_unparseable_date(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_for_leaderboard(api_key_rows=[], token_rows=[], user_rows=[])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as error:
        await get_user_leaderboard(
            user_api_key_dict=_ADMIN, start_date="07/01/2026", end_date="2026-01-07", custom_llm_provider=None
        )

    assert error.value.status_code == 400
    assert prisma.db.query_raw.await_count == 0


@pytest.mark.asyncio
async def test_daily_active_users_keeps_the_tag_pattern_after_the_provider_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([{"tag": "User-Agent:curl", "active_users": 1, "date": "2026-08-01"}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_daily_active_users(
        tag_filter="User-Agent:curl",
        tag_filters=None,
        custom_llm_provider="hosted_vllm",
        user_api_key_dict=_ADMIN,
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["hosted_vllm", "%User-Agent:curl%"]
    assert "dts.custom_llm_provider = $3" in sql_query
    assert "dts.tag ILIKE $4" in sql_query


@pytest.mark.asyncio
async def test_daily_active_users_numbers_each_tag_after_the_provider_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_daily_active_users(
        tag_filter=None,
        tag_filters=["curl", "prod"],
        custom_llm_provider="hosted_vllm",
        user_api_key_dict=_ADMIN,
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["hosted_vllm", "curl", "prod"]
    assert "dts.tag = $4 OR dts.tag = $5" in sql_query


@pytest.mark.asyncio
async def test_daily_active_users_uses_the_requested_window_instead_of_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_daily_active_users(
        start_date="2026-01-01",
        end_date="2026-01-07",
        tag_filter=None,
        tag_filters=None,
        custom_llm_provider=None,
        user_api_key_dict=_ADMIN,
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params == ["2026-01-01", "2026-01-08"]
    assert "dts.date >= $1 AND dts.date < $2" in sql_query


@pytest.mark.asyncio
async def test_daily_active_users_rejects_an_unparseable_date(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as error:
        await get_daily_active_users(
            start_date="yesterday",
            end_date="2026-01-07",
            tag_filter=None,
            tag_filters=None,
            custom_llm_provider=None,
            user_api_key_dict=_ADMIN,
        )

    assert error.value.status_code == 400


@pytest.mark.asyncio
async def test_monthly_active_users_covers_the_selected_number_of_months(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_monthly_active_users(
        months=3,
        tag_filter=None,
        tag_filters=None,
        custom_llm_provider=None,
        user_api_key_dict=_ADMIN,
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert "WHERE month_offset < 3" in sql_query
    assert "month_offset < 7" not in sql_query
    # The window has to cover the requested months, so it starts months * 30 - 1 days before it ends.
    window_start, window_end = (datetime.strptime(value, "%Y-%m-%d") for value in params)
    assert (window_end - window_start).days == 3 * 30 - 1


@pytest.mark.asyncio
async def test_monthly_active_users_labels_buckets_with_the_month_and_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning(
        [
            {
                "tag": "prod",
                "active_users": 2,
                "date": " Jan 2026",
                "period_start": "2025-12-19",
                "period_end": "2026-01-17",
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_monthly_active_users(
        months=7,
        tag_filter=None,
        tag_filters=None,
        custom_llm_provider=None,
        user_api_key_dict=_ADMIN,
    )

    sql_query, *_ = prisma.db.query_raw.await_args.args
    assert "'Mon YYYY'" in sql_query
    assert response.results == [
        TagActiveUsersResponse(
            tag="prod",
            active_users=2,
            date="Jan 2026",
            period_start="2025-12-19",
            period_end="2026-01-17",
        )
    ]


@pytest.mark.asyncio
async def test_user_daily_count_groups_by_day_across_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([{"date": "2026-01-02", "active_users": 9}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_user_count_daily_active_users(
        user_api_key_dict=_ADMIN, start_date="2026-01-01", end_date="2026-01-02", custom_llm_provider=None
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params == ["2026-01-01", "2026-01-03"]
    assert "COUNT(DISTINCT vt.user_id)" in sql_query
    assert "GROUP BY dts.date" in sql_query
    # The end date is exclusive, so a range ending on the 2nd cannot pick up the 3rd.
    assert "dts.date >= $1 AND dts.date < $2" in sql_query
    assert response.results == [UserActiveUsersItem(date="2026-01-02", active_users=9)]


@pytest.mark.asyncio
async def test_user_daily_count_rejects_an_unparseable_date(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as error:
        await get_user_count_daily_active_users(
            user_api_key_dict=_ADMIN, start_date="not-a-date", end_date="2026-01-02", custom_llm_provider=None
        )

    assert error.value.status_code == 400


@pytest.mark.asyncio
async def test_user_weekly_count_buckets_by_week_and_labels_each_one(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning(
        [
            {
                "date": "Week 7 (Jan 02)",
                "active_users": 4,
                "period_start": "2025-12-27",
                "period_end": "2026-01-02",
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_user_count_weekly_active_users(user_api_key_dict=_ADMIN, custom_llm_provider=None)

    sql_query, *_ = prisma.db.query_raw.await_args.args
    assert "GROUP BY week_offset" in sql_query
    assert response.results[0].date == "Week 7 (Jan 02)"
    assert response.results[0].period_start == "2025-12-27"


@pytest.mark.asyncio
async def test_user_monthly_count_covers_the_selected_months(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([{"date": " Jan 2026", "active_users": 3}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_user_count_monthly_active_users(
        user_api_key_dict=_ADMIN, months=3, custom_llm_provider=None
    )

    sql_query, start_date, end_date = prisma.db.query_raw.await_args.args
    assert "WHERE month_offset < 3" in sql_query
    assert (datetime.strptime(end_date, "%Y-%m-%d") - datetime.strptime(start_date, "%Y-%m-%d")).days == 3 * 30 - 1
    assert response.results[0].date == "Jan 2026"


@pytest.mark.asyncio
async def test_user_counts_carry_the_provider_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_user_count_weekly_active_users(user_api_key_dict=_ADMIN, custom_llm_provider="hosted_vllm")

    sql_query, start_date, end_date, *provider = prisma.db.query_raw.await_args.args
    assert provider == ["hosted_vllm"]
    assert "dts.custom_llm_provider = $3" in sql_query


@pytest.mark.asyncio
async def test_team_filter_narrows_tag_views_to_that_teams_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_daily_active_users(
        start_date=None,
        end_date=None,
        tag_filter=None,
        tag_filters=None,
        custom_llm_provider=None,
        team_id="team-a",
        user_api_key_dict=_ADMIN,
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["team-a"]
    assert "vt.team_id = $3" in sql_query


@pytest.mark.asyncio
async def test_team_filter_keeps_its_placeholder_aligned_with_the_tag_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_monthly_active_users(
        months=3,
        tag_filter=None,
        tag_filters=["User-Agent:curl"],
        custom_llm_provider="hosted_vllm",
        team_id="team-a",
        user_api_key_dict=_ADMIN,
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["hosted_vllm", "team-a", "User-Agent:curl"]
    assert "dts.custom_llm_provider = $3" in sql_query
    assert "vt.team_id = $4" in sql_query
    assert "dts.tag = $5" in sql_query


@pytest.mark.asyncio
async def test_team_filter_reaches_the_distinct_user_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_user_count_daily_active_users(
        user_api_key_dict=_ADMIN, start_date=None, end_date=None, custom_llm_provider=None, team_id="team-a"
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["team-a"]
    assert "vt.team_id = $3" in sql_query


@pytest.mark.asyncio
async def test_leaderboard_resolves_keys_only_within_the_selected_team(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_for_leaderboard(
        api_key_rows=[{"api_key": "hashed-a", "request_count": 4}],
        token_rows=[SimpleNamespace(token="hashed-a", user_id="user-a", team_id="team-a")],
        user_rows=[SimpleNamespace(user_id="user-a", user_email="a@example.com")],
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_user_leaderboard(user_api_key_dict=_ADMIN, team_id="team-a")

    token_query: Final = prisma.db.litellm_verificationtoken.find_many.await_args.kwargs["where"]
    assert token_query == {"token": {"in": ["hashed-a"]}, "team_id": "team-a"}
    assert [(entry.user_id, entry.request_count) for entry in response.results] == [("user-a", 4)]


@pytest.mark.asyncio
async def test_team_filter_composes_with_the_tag_summary_left_join(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_tag_summary(
        user_api_key_dict=_ADMIN,
        start_date="2026-01-01",
        end_date="2026-01-07",
        tag_filter=None,
        tag_filters=None,
        custom_llm_provider=None,
        team_id="team-a",
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["team-a"]
    assert 'LEFT JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token' in sql_query
    assert "vt.team_id = $3" in sql_query
