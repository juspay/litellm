from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.management_endpoints.user_agent_analytics_endpoints import (
    ActiveUsersAnalyticsResponse,
    DistinctTagResponse,
    DistinctTagsResponse,
    TagActiveUsersResponse,
    LeaderboardUser,
    get_daily_active_users,
    get_distinct_user_agent_tags,
    get_user_leaderboard,
)


def _prisma_returning(rows: list[dict[str, object]]) -> SimpleNamespace:
    return SimpleNamespace(db=SimpleNamespace(query_raw=AsyncMock(return_value=rows)))


@pytest.mark.asyncio
async def test_distinct_user_agent_tags_are_read_from_the_raw_query_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([{"tag": "User-Agent:curl", "usage_count": 7}, {"tag": "prod", "usage_count": 2}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_distinct_user_agent_tags(user_api_key_dict=UserAPIKeyAuth())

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
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert response == ActiveUsersAnalyticsResponse(
        results=[TagActiveUsersResponse(tag="User-Agent:curl", active_users=3, date="2026-08-01")]
    )
    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["User-Agent:curl", "prod"]
    assert "dts.tag = $3 OR dts.tag = $4" in sql_query


def _prisma_with_tables(tag_rows: list[object], token_rows: list[object], user_rows: list[object]) -> SimpleNamespace:
    return SimpleNamespace(
        db=SimpleNamespace(
            litellm_dailytagspend=SimpleNamespace(find_many=AsyncMock(return_value=tag_rows)),
            litellm_verificationtoken=SimpleNamespace(find_many=AsyncMock(return_value=token_rows)),
            litellm_usertable=SimpleNamespace(find_many=AsyncMock(return_value=user_rows)),
        )
    )


def _tag_spend(api_key: str, api_requests: int) -> SimpleNamespace:
    return SimpleNamespace(api_key=api_key, api_requests=api_requests)


@pytest.mark.asyncio
async def test_leaderboard_sums_every_key_a_user_owns_before_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_with_tables(
        tag_rows=[_tag_spend("key-a", 3), _tag_spend("key-b", 5), _tag_spend("key-c", 4)],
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

    response: Final = await get_user_leaderboard(limit=10, custom_llm_provider=None)

    assert response.results == [
        LeaderboardUser(user_id="user-1", user_email="one@example.com", request_count=8),
        LeaderboardUser(user_id="user-2", user_email=None, request_count=4),
    ]


@pytest.mark.asyncio
async def test_leaderboard_limit_keeps_the_users_with_the_most_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_with_tables(
        tag_rows=[_tag_spend("key-a", 1), _tag_spend("key-b", 9), _tag_spend("key-c", 5)],
        token_rows=[
            SimpleNamespace(token="key-a", user_id="user-a"),
            SimpleNamespace(token="key-b", user_id="user-b"),
            SimpleNamespace(token="key-c", user_id="user-c"),
        ],
        user_rows=[],
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_user_leaderboard(limit=2, custom_llm_provider=None)

    assert [entry.user_id for entry in response.results] == ["user-b", "user-c"]


@pytest.mark.asyncio
async def test_leaderboard_narrows_the_spend_query_to_one_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_with_tables(tag_rows=[], token_rows=[], user_rows=[])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await get_user_leaderboard(limit=10, custom_llm_provider="hosted_vllm")
    filtered: Final = prisma.db.litellm_dailytagspend.find_many.await_args.kwargs["where"]
    assert filtered["custom_llm_provider"] == "hosted_vllm"

    await get_user_leaderboard(limit=10, custom_llm_provider=None)
    unfiltered: Final = prisma.db.litellm_dailytagspend.find_many.await_args.kwargs["where"]
    assert "custom_llm_provider" not in unfiltered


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
        user_api_key_dict=UserAPIKeyAuth(),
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
        user_api_key_dict=UserAPIKeyAuth(),
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["hosted_vllm", "curl", "prod"]
    assert "dts.tag = $4 OR dts.tag = $5" in sql_query
