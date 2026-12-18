from collections.abc import Mapping, Sequence
from datetime import date
from types import SimpleNamespace
from typing import Final, cast

import pytest
from fastapi import HTTPException

from litellm.proxy.spend_tracking.spend_log_api_key_scope import (
    SPEND_LOG_API_KEY_SCOPE_MAX_KEYS,
    spend_log_api_keys_for_user,
)
from litellm.proxy.utils import PrismaClient
from tests.unit.proxy.db.fake_prisma_engine import ReadTargetOf, statement_timeout_error


def _flat(sql: str) -> str:
    return " ".join(sql.split())


_SINGLE_USER_SQL: Final = _flat(
    """
    SELECT DISTINCT api_key FROM (
        SELECT api_key FROM "LiteLLM_DailyUserSpend"
        WHERE user_id = $1 AND date >= $2 AND date <= $3
        UNION ALL
        SELECT token AS api_key FROM "LiteLLM_VerificationToken" WHERE user_id = $1
    ) owned
    LIMIT $4
    """
)

_MULTI_USER_SQL: Final = _flat(
    """
    SELECT DISTINCT api_key FROM (
        SELECT api_key FROM "LiteLLM_DailyUserSpend"
        WHERE user_id = ANY($1::text[]) AND date >= $2 AND date <= $3
        UNION ALL
        SELECT token AS api_key FROM "LiteLLM_VerificationToken" WHERE user_id = ANY($1::text[])
    ) owned
    LIMIT $4
    """
)


class _ScopeStorage:
    def __init__(self, rows: Sequence[Mapping[str, object]] = (), error: Exception | None = None) -> None:
        self.rows: Final = tuple(rows)
        self.error: Final = error
        self.reads: tuple[tuple[str, tuple[object, ...]], ...] = ()

    async def query_raw(self, sql: str, *params: object) -> tuple[Mapping[str, object], ...]:
        self.reads = (*self.reads, (_flat(sql), params))
        if self.error is not None:
            raise self.error
        return self.rows


def _prisma(storage: _ScopeStorage) -> PrismaClient:
    return cast(PrismaClient, SimpleNamespace(read_db=ReadTargetOf(storage)))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selected_user",
    ["alice", ("alice",), ["alice"]],
    ids=["scalar", "singleton-tuple", "singleton-list"],
)
async def test_scalar_and_single_user_sequences_preserve_the_scalar_lookup(
    selected_user: str | Sequence[str],
) -> None:
    storage: Final = _ScopeStorage(rows=({"api_key": "sk-live"}, {"api_key": "sk-deleted"}))

    keys: Final = await spend_log_api_keys_for_user(
        _prisma(storage), selected_user, date(2026, 1, 1), date(2026, 1, 31)
    )

    assert keys == ("sk-live", "sk-deleted", "")
    assert storage.reads == (
        (_SINGLE_USER_SQL, ("alice", "2025-12-31", "2026-02-01", SPEND_LOG_API_KEY_SCOPE_MAX_KEYS + 1)),
    )


@pytest.mark.asyncio
async def test_multiple_users_bind_one_ordered_text_array_to_both_owner_sources() -> None:
    storage: Final = _ScopeStorage(rows=({"api_key": "sk-carol"}, {"api_key": "sk-alice"}))
    selected_users: Final = ("carol", "alice", "carol")

    keys: Final = await spend_log_api_keys_for_user(
        _prisma(storage), selected_users, date(2026, 1, 1), date(2026, 1, 31)
    )

    assert keys == ("sk-carol", "sk-alice", "")
    assert storage.reads == (
        (_MULTI_USER_SQL, (["carol", "alice", "carol"], "2025-12-31", "2026-02-01", 5001)),
    )


@pytest.mark.asyncio
async def test_a_key_list_at_the_cap_still_narrows_the_spend_log_read() -> None:
    expected_keys: Final = tuple(f"sk-{index}" for index in range(SPEND_LOG_API_KEY_SCOPE_MAX_KEYS))
    storage: Final = _ScopeStorage(rows=tuple({"api_key": key} for key in expected_keys))

    keys: Final = await spend_log_api_keys_for_user(
        _prisma(storage), ("alice", "bob"), date(2026, 1, 1), date(2026, 1, 31)
    )

    assert keys == (*expected_keys, "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_count",
    [0, SPEND_LOG_API_KEY_SCOPE_MAX_KEYS + 1],
    ids=["no-known-keys", "one-key-over-the-cap"],
)
async def test_an_empty_or_over_cap_key_list_does_not_narrow_the_spend_log_read(key_count: int) -> None:
    storage: Final = _ScopeStorage(rows=tuple({"api_key": f"sk-{index}"} for index in range(key_count)))

    keys: Final = await spend_log_api_keys_for_user(
        _prisma(storage), ("alice", "bob"), date(2026, 1, 1), date(2026, 1, 31)
    )

    assert keys is None


@pytest.mark.asyncio
async def test_a_multi_user_query_error_is_not_silently_treated_as_an_unscoped_read() -> None:
    from prisma.errors import DataError

    failure: Final = DataError(
        data={"user_facing_error": {"is_panic": False, "message": "relation does not exist"}}
    )
    storage: Final = _ScopeStorage(error=failure)

    with pytest.raises(DataError) as exc_info:
        await spend_log_api_keys_for_user(
            _prisma(storage), ("alice", "bob"), date(2026, 1, 1), date(2026, 1, 31)
        )

    assert exc_info.value is failure


@pytest.mark.asyncio
async def test_a_multi_user_statement_timeout_keeps_the_documented_503_response() -> None:
    storage: Final = _ScopeStorage(error=statement_timeout_error())

    with pytest.raises(HTTPException) as exc_info:
        await spend_log_api_keys_for_user(
            _prisma(storage), ("alice", "bob"), date(2026, 1, 1), date(2026, 1, 31)
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == {
        "error": "Spend log key lookup took longer than 30s. Pick a shorter date range"
    }
