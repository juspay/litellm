import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from litellm.proxy._types import ProxyException

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.spend_tracking.spend_management_endpoints import (
    _error_stats_bucket,
    ui_view_error_stats,
)


def _prisma_returning(rows: list[dict[str, object]]) -> SimpleNamespace:
    return SimpleNamespace(db=SimpleNamespace(query_raw=AsyncMock(return_value=rows)))


_UNSET_FILTERS: Final = {
    "api_key": None,
    "team_id": None,
    "request_id": None,
    "user_id": None,
    "end_user": None,
    "status_filter": None,
    "model": None,
    "model_id": None,
    "model_group": None,
    "key_alias": None,
    "error_code": None,
    "error_message": None,
}


async def _error_stats(**overrides: object) -> dict[str, object]:
    """Call the endpoint with every unset query param bound, since a direct call skips FastAPI defaults."""
    return await ui_view_error_stats(**{**_UNSET_FILTERS, **overrides})  # type: ignore[arg-type]


def _lookup_never_called():
    async def lookup(*args: object, **kwargs: object) -> tuple[str, ...]:
        raise AssertionError("an admin's error stats must not resolve team lookup")

    return lookup


@pytest.mark.asyncio
async def test_error_stats_counts_each_error_class_in_its_own_time_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    bucket: Final = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    prisma: Final = _prisma_returning(
        [
            {"time_bucket": bucket + timedelta(minutes=2), "extracted_error": "RateLimitError", "count": 3},
            {"time_bucket": bucket, "extracted_error": "RateLimitError", "count": 5},
            {"time_bucket": bucket, "extracted_error": "AuthenticationError", "count": 9},
        ]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await _error_stats(
        log_team_lookup=_lookup_never_called(),
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 06:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert response["time_bucket_size"] == "2 minutes"
    assert response["data"] == [
        {"time_bucket": bucket.isoformat(), "extracted_error": "AuthenticationError", "count": 9},
        {"time_bucket": bucket.isoformat(), "extracted_error": "RateLimitError", "count": 5},
        {"time_bucket": (bucket + timedelta(minutes=2)).isoformat(), "extracted_error": "RateLimitError", "count": 3},
    ]


@pytest.mark.asyncio
async def test_error_stats_reports_the_bucket_that_matches_the_window_width(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await _error_stats(
        log_team_lookup=_lookup_never_called(),
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-05 00:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    sql_query: Final = prisma.db.query_raw.await_args.args[0]
    assert response["time_bucket_size"] == "20 minutes"
    assert "EXTRACT(EPOCH FROM \"startTime\") / 1200" in sql_query


@pytest.mark.asyncio
async def test_error_stats_names_rows_that_recorded_no_error_class(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([{"time_bucket": None, "extracted_error": None, "count": 2}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await _error_stats(
        log_team_lookup=_lookup_never_called(),
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert response["data"] == [{"time_bucket": "", "extracted_error": "Unknown Error", "count": 2}]


@pytest.mark.asyncio
async def test_error_stats_rejects_a_missing_window_before_querying(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(ProxyException) as error:
        await ui_view_error_stats(
            log_team_lookup=_lookup_never_called(),
            start_date="2026-01-01 00:00:00",
            end_date=None,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert prisma.db.query_raw.await_count == 0
    assert str(error.value.code) == "400"


@pytest.mark.asyncio
async def test_error_stats_rejects_an_unparseable_window_as_a_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(ProxyException) as error:
        await ui_view_error_stats(
            log_team_lookup=_lookup_never_called(),
            start_date="yesterday",
            end_date="2026-01-01 00:00:00",
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert prisma.db.query_raw.await_count == 0
    assert str(error.value.code) == "400"


@pytest.mark.asyncio
async def test_error_stats_bounds_the_count_to_both_ends_of_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await _error_stats(
        log_team_lookup=_lookup_never_called(),
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 06:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params == [
        datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 1, 1, 6, 0, tzinfo=timezone.utc),
    ]
    assert '"startTime" >= ($1::timestamptz' in sql_query
    assert '"startTime" <= ($2::timestamptz' in sql_query


@pytest.mark.asyncio
async def test_error_stats_filters_the_count_to_the_team_it_was_asked_about(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await _error_stats(
        log_team_lookup=_lookup_never_called(),
        team_id="team-a",
        api_key="hashed-key",
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["team-a", "hashed-key"]
    assert "team_id = $3" in sql_query
    assert "api_key = $4" in sql_query


@pytest.mark.asyncio
async def test_error_stats_matches_the_key_alias_the_proxy_stored_not_a_substring_of_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await _error_stats(
        log_team_lookup=_lookup_never_called(),
        key_alias="prod-client",
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["prod-client"]
    assert "metadata->>'user_api_key_alias' = $3" in sql_query
    assert "LIKE" not in sql_query


@pytest.mark.asyncio
async def test_error_stats_treats_success_as_success_or_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await _error_stats(
        log_team_lookup=_lookup_never_called(),
        status_filter="success",
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert "status = 'success' OR status IS NULL" in sql_query
    assert params == [
        datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc),
    ]


@pytest.mark.asyncio
async def test_error_stats_mixed_successes_and_failures_keep_unset_status(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await _error_stats(
        log_team_lookup=_lookup_never_called(),
        status_filter=["success", "failure"],
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert "status = ANY($3::text[]) OR status IS NULL" in sql_query
    assert params[2:] == [["success", "failure"]]


@pytest.mark.asyncio
async def test_error_stats_rejects_unknown_cache_filters_before_querying(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(ProxyException) as error:
        await _error_stats(
            log_team_lookup=_lookup_never_called(),
            cache_hit_filter=["hit", "not-a-cache-state"],
            start_date="2026-01-01 00:00:00",
            end_date="2026-01-01 01:00:00",
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert error.value.code == "400"
    assert error.value.param == "cache_hit_filter"
    prisma.db.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_error_stats_refuses_a_team_the_caller_does_not_administer(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = SimpleNamespace(
        db=SimpleNamespace(query_raw=AsyncMock(return_value=[]), litellm_teamtable=SimpleNamespace(find_unique=AsyncMock(return_value=None))),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as error:
        await ui_view_error_stats(
            log_team_lookup=_lookup_never_called(),
            team_id="someone-elses-team",
            start_date="2026-01-01 00:00:00",
            end_date="2026-01-01 01:00:00",
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="user-a"),
        )

    assert error.value.status_code == 403
    assert prisma.db.query_raw.await_count == 0


def test_error_stats_bucket_widens_with_the_window() -> None:
    assert _error_stats_bucket(1) == ("2 minutes", 120)
    assert _error_stats_bucket(23) == ("5 minutes", 300)
    assert _error_stats_bucket(71) == ("10 minutes", 600)
    assert _error_stats_bucket(167) == ("20 minutes", 1200)
    assert _error_stats_bucket(168) == ("1 hour", 3600)


@pytest.mark.asyncio
async def test_error_stats_counts_only_rows_a_non_admin_may_read(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    async def permitted_teams(auth: UserAPIKeyAuth) -> tuple[str, ...]:
        assert auth.user_id == "user-a"
        return ("team-a",)

    await _error_stats(
        log_team_lookup=permitted_teams,
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="user-a"),
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["user-a", ("team-a",)]
    assert '("user" = $3 OR team_id = ANY($4::text[]))' in sql_query


@pytest.mark.asyncio
async def test_error_stats_counts_no_rows_when_a_non_admin_may_read_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    async def no_teams(auth: UserAPIKeyAuth) -> tuple[str, ...]:
        assert auth.user_id is None
        return ()

    await _error_stats(
        log_team_lookup=no_teams,
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.CUSTOMER, user_id=None),
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert "FALSE" in sql_query
    assert len(params) == 2


def _placeholders(sql: str) -> list[int]:
    return [int(found) for found in re.findall(r"\$(\d+)", sql)]


@pytest.mark.asyncio
async def test_an_error_code_filter_narrows_the_counts_to_that_code(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await _error_stats(
        log_team_lookup=_lookup_never_called(),
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        error_code="429",
    )

    sql_query: Final = prisma.db.query_raw.await_args.args[0]
    params: Final = prisma.db.query_raw.await_args.args[1:]
    assert "(metadata::jsonb)->'error_information'->>'error_code' = $" in sql_query
    assert "429" in params


@pytest.mark.asyncio
async def test_an_error_message_filter_matches_on_a_substring(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await _error_stats(
        log_team_lookup=_lookup_never_called(),
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        error_message="rate limit",
    )

    sql_query: Final = prisma.db.query_raw.await_args.args[0]
    params: Final = prisma.db.query_raw.await_args.args[1:]
    assert "(metadata::jsonb)->'error_information'->>'error_message' LIKE $" in sql_query
    assert "%rate limit%" in params


@pytest.mark.asyncio
async def test_no_error_filter_leaves_the_counts_unfiltered(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await _error_stats(
        log_team_lookup=_lookup_never_called(),
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    sql_query: Final = prisma.db.query_raw.await_args.args[0]
    assert "'error_code' = $" not in sql_query
    assert "'error_message' LIKE $" not in sql_query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filters",
    (
        {"error_code": "429"},
        {"error_message": "rate limit"},
        {"error_code": "429", "error_message": "rate limit"},
        {"error_code": "429", "error_message": "rate limit", "key_alias": "alpha", "user_id": "u-1"},
        {"error_message": "rate limit", "status_filter": "failure", "model_group": "gpt-4"},
    ),
    ids=("code", "message", "both", "both-with-other-filters", "message-with-status-and-model"),
)
async def test_every_placeholder_still_has_a_parameter_after_the_error_filters_are_added(
    monkeypatch: pytest.MonkeyPatch, filters: dict[str, object]
) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    await _error_stats(
        log_team_lookup=_lookup_never_called(),
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        **filters,
    )

    sql_query: Final = prisma.db.query_raw.await_args.args[0]
    params: Final = prisma.db.query_raw.await_args.args[1:]
    numbers: Final = _placeholders(sql_query)
    assert numbers == list(range(1, len(numbers) + 1))
    assert len(params) == len(numbers)


@pytest.mark.asyncio
async def test_error_stats_success_keeps_non_admin_scope_bindings_contiguous_without_status_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    async def permitted_teams(auth: UserAPIKeyAuth) -> tuple[str, ...]:
        assert auth.user_id == "user-a"
        return ("team-a",)

    await _error_stats(
        log_team_lookup=permitted_teams,
        status_filter="success",
        start_date="2026-01-01 00:00:00",
        end_date="2026-01-01 01:00:00",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="user-a"),
    )

    sql_query, *params = prisma.db.query_raw.await_args.args
    assert "status = 'success' OR status IS NULL" in sql_query
    assert '("user" = $3 OR team_id = ANY($4::text[]))' in sql_query
    assert sorted(set(_placeholders(sql_query))) == [1, 2, 3, 4]
    assert params == [
        datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc),
        "user-a",
        ("team-a",),
    ]
