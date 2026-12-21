"""
User Agent Analytics Endpoints

This module provides optimized endpoints for tracking user agent activity metrics including:
- Daily Active Users (DAU) by tags for configurable number of days
- Weekly Active Users (WAU) by tags for configurable number of weeks
- Monthly Active Users (MAU) by tags for configurable number of months
- Summary analytics by tags

These endpoints use optimized single SQL queries with joins to efficiently calculate
user metrics from tag activity data and return time series for dashboard visualization.
"""

from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from itertools import groupby
from operator import itemgetter
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Protocol, TypeVar, overload

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ConfigDict, TypeAdapter

from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DailyTagSpend as PrismaDailyTagSpendRow
    from prisma.models import LiteLLM_UserTable as PrismaUserRow
    from prisma.models import LiteLLM_VerificationToken as PrismaVerificationTokenRow

    from litellm.proxy.utils import PrismaClient

from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.repositories.table_repositories import DailyTagSpendRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import (
    VerificationTokenRepository,
)

# Constants for analytics periods
MAX_DAYS: Final = 7  # Number of days to show in DAU analytics
MAX_WEEKS: Final = 7  # Number of weeks to show in WAU analytics
MAX_MONTHS: Final = 7  # Number of months to show in MAU analytics
LEADERBOARD_DAYS: Final = 7  # Default window for the user leaderboard
MAX_TAGS: Final = 250  # Maximum number of distinct tags to return

router: Final = APIRouter()


class TagActiveUsersResponse(LiteLLMBaseModel):
    """Response for tag active users metrics"""

    tag: str
    active_users: int
    date: str  # The specific date or period identifier
    period_start: str | None = None  # For WAU/MAU, this will be the start of the period
    period_end: str | None = None  # For WAU/MAU, this will be the end of the period


class ActiveUsersAnalyticsResponse(LiteLLMBaseModel):
    """Response for active users analytics"""

    results: list[TagActiveUsersResponse]


class TagSummaryMetrics(LiteLLMBaseModel):
    """Summary metrics for a tag"""

    tag: str
    unique_users: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_tokens: int
    total_spend: float


class TagSummaryResponse(LiteLLMBaseModel):
    """Response for tag summary analytics"""

    results: list[TagSummaryMetrics]


class DistinctTagResponse(LiteLLMBaseModel):
    """Response for distinct user agent tags"""

    tag: str


class DistinctTagsResponse(LiteLLMBaseModel):
    """Response for all distinct user agent tags"""

    results: list[DistinctTagResponse]


class PerUserMetrics(LiteLLMBaseModel):
    """Metrics for individual user"""

    user_id: str
    user_email: str | None = None
    user_agent: str | None = None
    successful_requests: int = 0
    failed_requests: int = 0
    total_requests: int = 0
    total_tokens: int = 0
    spend: float = 0.0


class PerUserAnalyticsResponse(LiteLLMBaseModel):
    """Response for per-user analytics"""

    results: list[PerUserMetrics]
    total_count: int
    page: int
    page_size: int
    total_pages: int


class _DistinctTagRow(LiteLLMBaseModel):
    tag: str


class UserActiveUsersItem(LiteLLMBaseModel):
    """Unique users in one bucket, summed across every user agent tag"""

    model_config = ConfigDict(frozen=True)

    date: str
    active_users: int
    period_start: str | None = None
    period_end: str | None = None


class UserActiveUsersResponse(LiteLLMBaseModel):
    """Unique user counts per bucket, across every user agent tag"""

    model_config = ConfigDict(frozen=True)

    results: list[UserActiveUsersItem]


class _ActiveUserCountRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    date: str
    active_users: int
    period_start: str | None = None
    period_end: str | None = None


class _ActiveUsersRow(LiteLLMBaseModel):
    tag: str
    active_users: int
    date: str
    period_start: str | None = None
    period_end: str | None = None


class _ApiKeyRequestCountRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    api_key: str
    request_count: float | int | str | None = None


class _TagSummaryRow(LiteLLMBaseModel):
    tag: str
    unique_users: int | None = None
    total_requests: float | int | str | None = None
    successful_requests: float | int | str | None = None
    failed_requests: float | int | str | None = None
    total_tokens: float | int | str | None = None
    total_spend: float | int | str | None = None


_DISTINCT_TAG_ROWS: Final = TypeAdapter(list[_DistinctTagRow])
_ACTIVE_USERS_ROWS: Final = TypeAdapter(list[_ActiveUsersRow])
_ACTIVE_USER_COUNT_ROWS: Final = TypeAdapter(list[_ActiveUserCountRow])
_TAG_SUMMARY_ROWS: Final = TypeAdapter(list[_TagSummaryRow])
_API_KEY_REQUEST_COUNT_ROWS: Final = TypeAdapter(list[_ApiKeyRequestCountRow])

_RowT_co = TypeVar("_RowT_co", covariant=True)

if TYPE_CHECKING:

    class _TableOps(Protocol[_RowT_co]):
        async def find_many(self, where: Mapping[str, object] | None = None) -> Sequence[_RowT_co]: ...


@overload
def _typed_table(repo: DailyTagSpendRepository) -> "_TableOps[PrismaDailyTagSpendRow]": ...
@overload
def _typed_table(repo: VerificationTokenRepository) -> "_TableOps[PrismaVerificationTokenRow]": ...
@overload
def _typed_table(repo: UserRepository) -> "_TableOps[PrismaUserRow]": ...
def _typed_table(repo: DailyTagSpendRepository | VerificationTokenRepository | UserRepository) -> object:
    return repo.table


async def _assert_caller_can_view_analytics(user_api_key_dict: UserAPIKeyAuth, team_id: str | None) -> None:
    """Hold these proxy-wide analytics to admins at the handler, as the fork does (#306, #308).

    Route allowlists and a key's allowed_routes can let a non-admin key reach these paths, so the handlers do
    not rely on the route gate. Proxy admins and view-only admins see everything. A non-admin naming a team must
    be allowed to read that team's logs, the spend-log rule. A non-admin without a team gets nothing, since the
    results are cross-tenant aggregates."""
    if user_api_key_dict.user_role in (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY):
        return
    if team_id is None:
        raise HTTPException(status_code=403, detail={"error": "User not authorized to view proxy-wide analytics"})
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global
    from litellm.proxy.spend_tracking.spend_management_endpoints import (  # noqa: PLC0415  # avoids an import cycle
        can_team_member_view_log,
    )

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": CommonProxyErrors.db_not_connected_error.value})
    if not await can_team_member_view_log(
        prisma_client=prisma_client, user_api_key_dict=user_api_key_dict, team_id=team_id
    ):
        raise HTTPException(status_code=403, detail={"error": "Not authorized to view analytics for this team"})


async def _query_raw(prisma_client: "PrismaClient", sql_query: str, *params: object) -> object:
    from litellm.proxy.utils import query_raw_rows

    return await query_raw_rows(prisma_client.db, sql_query, *params)


def _provider_and_team_filters(
    custom_llm_provider: str | None,
    team_id: str | None,
    bound_before: int,
) -> tuple[str, tuple[str, ...]]:
    """The provider and team AND clauses, plus their param values in placeholder order.

    Placeholders are numbered one after bound_before, the number of params the caller binds first.
    """
    filters: Final = (
        ("dts.custom_llm_provider", custom_llm_provider),
        ("vt.team_id", team_id),
    )
    bound: Final = tuple((column, value) for column, value in filters if value is not None)
    clauses: Final = "".join(
        f" AND {column} = ${bound_before + position}" for position, (column, _) in enumerate(bound, start=1)
    )
    return clauses, tuple(value for _, value in bound)


def _date_range(
    start_date: str | None,
    end_date: str | None,
    default_days: int,
) -> tuple[str, str]:
    """The inclusive start and exclusive end of the reporting window, as YYYY-MM-DD strings.

    An explicit end_date means that calendar day, so one day is added to make it exclusive. Without
    one, the window ends on tomorrow's UTC date. Raises ValueError when a caller passes an unparseable
    date, which the endpoints map to a 400.
    """
    end_day: Final = (
        date.fromisoformat(end_date) + timedelta(days=1)
        if end_date is not None
        else datetime.now(timezone.utc).date() + timedelta(days=1)
    )
    start_day: Final = date.fromisoformat(start_date) if start_date is not None else end_day - timedelta(days=default_days)
    return start_day.isoformat(), end_day.isoformat()


@router.get(
    "/tag/distinct",
    response_model=DistinctTagsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_distinct_user_agent_tags(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get all distinct user agent tags up to a maximum of {MAX_TAGS} tags.

    This endpoint returns all unique user agent tags found in the database,
    sorted by frequency of usage.

    Returns:
        DistinctTagsResponse: List of distinct user agent tags
    """
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=None)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        sql_query: Final = f"""
        SELECT 
            dts.tag,
            COUNT(*) as usage_count
        FROM "LiteLLM_DailyTagSpend" dts
        WHERE dts.tag LIKE 'User-Agent:%' OR dts.tag NOT LIKE '%:%'
        GROUP BY dts.tag
        ORDER BY usage_count DESC
        LIMIT {MAX_TAGS}
        """

        db_response: Final = _DISTINCT_TAG_ROWS.validate_python(await _query_raw(prisma_client, sql_query))

        results: Final = [DistinctTagResponse(tag=row.tag) for row in db_response]

        return DistinctTagsResponse(results=results)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch distinct user agent tags: {e}",
        )


@router.get(
    "/tag/dau",
    response_model=ActiveUsersAnalyticsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_daily_active_users(
    start_date: Annotated[
        str | None,
        Query(description="Start date in YYYY-MM-DD format (defaults to 7 days ago)"),
    ] = None,
    end_date: Annotated[
        str | None,
        Query(description="End date in YYYY-MM-DD format (defaults to today)"),
    ] = None,
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    custom_llm_provider: Annotated[
        str | None,
        Query(description="Filter by custom LLM provider (e.g., 'hosted_vllm') (optional)"),
    ] = None,
    team_id: Annotated[
        str | None,
        Query(description="Filter by team ID (optional)"),
    ] = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get Daily Active Users (DAU) by tags for the last {MAX_DAYS} days ending on UTC today + 1 day.

    This endpoint efficiently calculates unique users per tag for each of the last {MAX_DAYS} days
    using a single optimized SQL query, perfect for dashboard time series visualization.

    Args:
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)

    Returns:
        ActiveUsersAnalyticsResponse: DAU data by tag for each of the last {MAX_DAYS} days
    """
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=team_id)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        start_date_str, end_date_str = _date_range(start_date, end_date, MAX_DAYS)

        # Build SQL query with optional tag filter(s)
        provider_clause, provider_params = _provider_and_team_filters(custom_llm_provider, team_id, 2)
        params: Final = [start_date_str, end_date_str, *provider_params]
        where_clause = "WHERE dts.date >= $1 AND dts.date < $2 AND vt.user_id IS NOT NULL" + provider_clause

        # Handle multiple tag filters (takes precedence over single tag filter)
        if tag_filters and len(tag_filters) > 0:
            tag_conditions: Final[list[str]] = []
            for i, tag in enumerate(tag_filters):
                param_index = len(params) + 1
                tag_conditions.append(f"dts.tag = ${param_index}")
                params.append(tag)
            where_clause += f" AND ({' OR '.join(tag_conditions)})"
        elif tag_filter:
            params.append(f"%{tag_filter}%")
            where_clause += f" AND dts.tag ILIKE ${len(params)}"

        sql_query: Final = f"""
        SELECT 
            dts.tag,
            dts.date,
            COUNT(DISTINCT vt.user_id) as active_users
        FROM "LiteLLM_DailyTagSpend" dts
        INNER JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
        {where_clause}
        GROUP BY dts.tag, dts.date
        ORDER BY dts.date DESC, active_users DESC
        """

        db_response: Final = _ACTIVE_USERS_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))

        results: Final = [
            TagActiveUsersResponse(tag=row.tag, active_users=row.active_users, date=row.date) for row in db_response
        ]

        return ActiveUsersAnalyticsResponse(results=results)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format, use YYYY-MM-DD: {e}",
        )
    except Exception as e:  # noqa: BLE001  # mirrors the sibling endpoints, which map any query failure to a 500
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch DAU analytics: {e}",
        )


@router.get(
    "/tag/wau",
    response_model=ActiveUsersAnalyticsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_weekly_active_users(
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    custom_llm_provider: Annotated[
        str | None,
        Query(description="Filter by custom LLM provider (e.g., 'hosted_vllm') (optional)"),
    ] = None,
    team_id: Annotated[
        str | None,
        Query(description="Filter by team ID (optional)"),
    ] = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get Weekly Active Users (WAU) by tags for the last {MAX_WEEKS} weeks ending on UTC today + 1 day.

    Shows week-by-week breakdown:
    - Week 1 (Jan 1): Earliest week (7 weeks ago)
    - Week 2 (Jan 8): Next week (6 weeks ago)
    - Week 3 (Jan 15): Next week (5 weeks ago)
    - ... and so on for {MAX_WEEKS} weeks total
    - Week 7: Most recent week ending on UTC today + 1 day

    Args:
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)

    Returns:
        ActiveUsersAnalyticsResponse: WAU data by tag for each of the last {MAX_WEEKS} weeks with descriptive week labels (e.g., "Week 1 (Jan 1)")
    """
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=team_id)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        # Calculate end_date as UTC today + 1 day
        from datetime import timezone

        end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        end_date: Final = end_dt.strftime("%Y-%m-%d")

        # Calculate date range for all weeks (49 days total)
        # Start from 48 days before end_date to cover exactly MAX_WEEKS complete weeks
        start_dt: Final = end_dt - timedelta(days=(MAX_WEEKS * 7 - 1))  # MAX_WEEKS weeks * 7 days - 1
        start_date: Final = start_dt.strftime("%Y-%m-%d")

        # Build SQL query with optional tag filter(s)
        provider_clause, provider_params = _provider_and_team_filters(custom_llm_provider, team_id, 2)
        params: Final = [start_date, end_date, *provider_params]
        where_clause = "WHERE dts.date >= $1 AND dts.date <= $2 AND vt.user_id IS NOT NULL" + provider_clause

        # Handle multiple tag filters (takes precedence over single tag filter)
        if tag_filters and len(tag_filters) > 0:
            tag_conditions: Final[list[str]] = []
            for i, tag in enumerate(tag_filters):
                param_index = len(params) + 1
                tag_conditions.append(f"dts.tag = ${param_index}")
                params.append(tag)
            where_clause += f" AND ({' OR '.join(tag_conditions)})"
        elif tag_filter:
            params.append(f"%{tag_filter}%")
            where_clause += f" AND dts.tag ILIKE ${len(params)}"

        # Use window function to group by weeks with clear week numbering
        sql_query: Final = f"""
        WITH weekly_data AS (
            SELECT 
                dts.tag,
                dts.date,
                vt.user_id,
                -- Calculate week number (0 = Week 1 most recent, 1 = Week 2, etc.)
                FLOOR((DATE '{end_date}' - dts.date::date) / 7) as week_offset
            FROM "LiteLLM_DailyTagSpend" dts
            INNER JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
            {where_clause}
        )
        SELECT 
            tag,
            COUNT(DISTINCT user_id) as active_users,
            -- Week identifier with month and day (Week 1 (earliest), Week 2, etc.)
            'Week ' || ({MAX_WEEKS} - week_offset)::text || ' (' || 
            TO_CHAR(DATE '{end_date}' - (week_offset * 7 || ' days')::interval - '6 days'::interval, 'Mon DD') || ')' as date,
            -- Calculate week start and end dates for each week
            (DATE '{end_date}' - (week_offset * 7 || ' days')::interval - '6 days'::interval)::text as period_start,
            (DATE '{end_date}' - (week_offset * 7 || ' days')::interval)::text as period_end,
            week_offset
        FROM weekly_data
        WHERE week_offset < {MAX_WEEKS}
        GROUP BY tag, week_offset
        ORDER BY week_offset DESC, active_users DESC
        """

        db_response: Final = _ACTIVE_USERS_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))

        results: Final = [
            TagActiveUsersResponse(
                tag=row.tag,
                active_users=row.active_users,
                date=row.date,  # This will be "Week 1 (Jan 15)", "Week 2 (Jan 8)", etc.
                period_start=row.period_start,
                period_end=row.period_end,
            )
            for row in db_response
        ]

        return ActiveUsersAnalyticsResponse(results=results)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch WAU analytics: {e}",
        )


@router.get(
    "/tag/mau",
    response_model=ActiveUsersAnalyticsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_monthly_active_users(
    months: Annotated[
        int,
        Query(ge=1, le=12, description="Number of months to show (1-12)"),
    ] = MAX_MONTHS,
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    custom_llm_provider: Annotated[
        str | None,
        Query(description="Filter by custom LLM provider (e.g., 'hosted_vllm') (optional)"),
    ] = None,
    team_id: Annotated[
        str | None,
        Query(description="Filter by team ID (optional)"),
    ] = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get Monthly Active Users (MAU) by tags for the last N months ending on UTC today + 1 day.

    Shows month-by-month breakdown labelled with the month name and year, for example "December 2025".

    Args:
        months: Number of months to show (1-12, default: {MAX_MONTHS})
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)

    Returns:
        ActiveUsersAnalyticsResponse: MAU data by tag for each of the last N months
    """
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=team_id)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        end_dt: Final = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        ) + timedelta(days=1)
        end_date: Final = end_dt.strftime("%Y-%m-%d")
        start_dt: Final = end_dt - timedelta(days=(months * 30 - 1))
        start_date: Final = start_dt.strftime("%Y-%m-%d")

        # Build SQL query with optional tag filter(s)
        provider_clause, provider_params = _provider_and_team_filters(custom_llm_provider, team_id, 2)
        params: Final = [start_date, end_date, *provider_params]
        where_clause = "WHERE dts.date >= $1 AND dts.date <= $2 AND vt.user_id IS NOT NULL" + provider_clause

        # Handle multiple tag filters (takes precedence over single tag filter)
        if tag_filters and len(tag_filters) > 0:
            tag_conditions: Final[list[str]] = []
            for i, tag in enumerate(tag_filters):
                param_index = len(params) + 1
                tag_conditions.append(f"dts.tag = ${param_index}")
                params.append(tag)
            where_clause += f" AND ({' OR '.join(tag_conditions)})"
        elif tag_filter:
            params.append(f"%{tag_filter}%")
            where_clause += f" AND dts.tag ILIKE ${len(params)}"

        # Use window function to group by months (30-day periods), labelled by month name and year
        sql_query: Final = f"""
        WITH monthly_data AS (
            SELECT 
                dts.tag,
                dts.date,
                vt.user_id,
                -- Calculate month number (0 = most recent month, 1 = the month before, and so on)
                FLOOR((DATE '{end_date}' - dts.date::date) / 30) as month_offset
            FROM "LiteLLM_DailyTagSpend" dts
            INNER JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
            {where_clause}
        )
        SELECT 
            tag,
            COUNT(DISTINCT user_id) as active_users,
            -- Month label with the month name and year, for example "December 2025"
            TO_CHAR(DATE '{end_date}' - (month_offset * 30 || ' days')::interval - '29 days'::interval, 'Mon YYYY') as date,
            (DATE '{end_date}' - (month_offset * 30 || ' days')::interval - '29 days'::interval)::text as period_start,
            (DATE '{end_date}' - (month_offset * 30 || ' days')::interval)::text as period_end,
            month_offset
        FROM monthly_data
        WHERE month_offset < {months}
        GROUP BY tag, month_offset
        ORDER BY month_offset DESC, active_users DESC
        """

        db_response: Final = _ACTIVE_USERS_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))

        results: Final = [
            TagActiveUsersResponse(
                tag=row.tag,
                active_users=row.active_users,
                date=row.date.strip(),  # "Mon YYYY" labels pad short month names
                period_start=row.period_start,
                period_end=row.period_end,
            )
            for row in db_response
        ]

        return ActiveUsersAnalyticsResponse(results=results)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch MAU analytics: {e}",
        )


@router.get(
    "/tag/summary",
    response_model=TagSummaryResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_tag_summary(
    start_date: str = Query(description="Start date in YYYY-MM-DD format"),
    end_date: str = Query(description="End date in YYYY-MM-DD format"),
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    custom_llm_provider: Annotated[
        str | None,
        Query(description="Filter by custom LLM provider (e.g., 'hosted_vllm') (optional)"),
    ] = None,
    team_id: Annotated[
        str | None,
        Query(description="Filter by team ID (optional)"),
    ] = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get summary analytics for tags including unique users, requests, tokens, and spend.

    Args:
        start_date: Start date for the analytics period (YYYY-MM-DD)
        end_date: End date for the analytics period (YYYY-MM-DD)
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)

    Returns:
        TagSummaryResponse: Summary analytics data by tag
    """
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=team_id)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        # Validate date format
        datetime.strptime(start_date, "%Y-%m-%d")
        datetime.strptime(end_date, "%Y-%m-%d")

        # Build SQL query with optional tag filter(s)
        provider_clause, provider_params = _provider_and_team_filters(custom_llm_provider, team_id, 2)
        params: Final = [start_date, end_date, *provider_params]
        where_clause = "WHERE dts.date >= $1 AND dts.date <= $2" + provider_clause

        # Handle multiple tag filters (takes precedence over single tag filter)
        if tag_filters and len(tag_filters) > 0:
            tag_conditions: Final[list[str]] = []
            for i, tag in enumerate(tag_filters):
                param_index = len(params) + 1
                tag_conditions.append(f"dts.tag = ${param_index}")
                params.append(tag)
            where_clause += f" AND ({' OR '.join(tag_conditions)})"
        elif tag_filter:
            params.append(f"%{tag_filter}%")
            where_clause += f" AND dts.tag ILIKE ${len(params)}"

        sql_query: Final = f"""
        SELECT 
            dts.tag,
            COUNT(DISTINCT vt.user_id) as unique_users,
            SUM(dts.api_requests) as total_requests,
            SUM(dts.successful_requests) as successful_requests,
            SUM(dts.failed_requests) as failed_requests,
            SUM(dts.prompt_tokens + dts.completion_tokens) as total_tokens,
            SUM(dts.spend) as total_spend
        FROM "LiteLLM_DailyTagSpend" dts
        LEFT JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
        {where_clause}
        GROUP BY dts.tag
        ORDER BY total_requests DESC
        """

        db_response: Final = _TAG_SUMMARY_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))

        results: Final = [
            TagSummaryMetrics(
                tag=row.tag,
                unique_users=row.unique_users or 0,
                total_requests=int(row.total_requests or 0),
                successful_requests=int(row.successful_requests or 0),
                failed_requests=int(row.failed_requests or 0),
                total_tokens=int(row.total_tokens or 0),
                total_spend=float(row.total_spend or 0.0),
            )
            for row in db_response
        ]

        return TagSummaryResponse(results=results)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format. Use YYYY-MM-DD: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch tag summary analytics: {e}",
        )


@router.get(
    "/tag/user-agent/per-user-analytics",
    response_model=PerUserAnalyticsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_per_user_analytics(
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    page: int = Query(default=1, description="Page number for pagination", ge=1),
    page_size: int = Query(default=50, description="Items per page", ge=1, le=1000),
    custom_llm_provider: Annotated[
        str | None,
        Query(description="Filter by custom LLM provider (e.g., 'hosted_vllm') (optional)"),
    ] = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get per-user analytics including successful requests, tokens, and spend by individual users.

    This endpoint provides usage metrics broken down by individual users based on their
    tag activity during the last 30 days ending on UTC today + 1 day.

    Args:
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)
        page: Page number for pagination
        page_size: Number of items per page

    Returns:
        PerUserAnalyticsResponse: Analytics data broken down by individual users for the last 30 days
    """
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=None)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        # Calculate end_date as UTC today + 1 day
        from datetime import timezone

        end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        end_date: Final = end_dt.strftime("%Y-%m-%d")

        # Calculate date range (last 30 days)
        start_dt: Final = end_dt - timedelta(days=30)
        start_date: Final = start_dt.strftime("%Y-%m-%d")

        # Build where clause with date range
        where_clause: Final[dict[str, object]] = {"date": {"gte": start_date, "lte": end_date}}

        # Add tag filtering if provided
        if tag_filters and len(tag_filters) > 0:
            where_clause["tag"] = {"in": tag_filters}
        elif tag_filter:
            where_clause["tag"] = {"contains": tag_filter}

        # Get all tag records in the date range with optional tag filtering
        tag_records: Final = await _typed_table(DailyTagSpendRepository(prisma_client)).find_many(where=where_clause)

        # Get unique api_keys
        api_keys: Final = set(record.api_key for record in tag_records if record.api_key)

        if not api_keys:
            return PerUserAnalyticsResponse(
                results=[],
                total_count=0,
                page=page,
                page_size=page_size,
                total_pages=0,
            )

        # Lookup user_id for each api_key
        api_key_records: Final = await _typed_table(VerificationTokenRepository(prisma_client)).find_many(
            where={"token": {"in": list(api_keys)}}
        )

        # Create mapping from api_key to user_id
        api_key_to_user_id: Final = {record.token: record.user_id for record in api_key_records if record.user_id}

        # Get user emails for the user_ids
        user_ids: Final = list(set(api_key_to_user_id.values()))
        user_records: Final = await _typed_table(UserRepository(prisma_client)).find_many(
            where={"user_id": {"in": user_ids}}
        )

        # Create mapping from user_id to user_email
        user_id_to_email: Final = {record.user_id: record.user_email for record in user_records}

        # Aggregate metrics by user
        user_metrics: Final[dict[str, PerUserMetrics]] = {}

        for record in tag_records:
            if record.api_key in api_key_to_user_id:
                user_id = api_key_to_user_id[record.api_key]
                tag = record.tag  # Use the full tag as user_agent

                if user_id not in user_metrics:
                    user_metrics[user_id] = PerUserMetrics(
                        user_id=user_id,
                        user_email=user_id_to_email.get(user_id),
                        user_agent=tag,
                    )
                else:
                    # If tag is different, keep the first one or prioritize certain ones
                    if tag and not user_metrics[user_id].user_agent:
                        user_metrics[user_id].user_agent = tag

                # Aggregate metrics
                user_metrics[user_id].successful_requests += record.successful_requests or 0
                user_metrics[user_id].failed_requests += record.failed_requests or 0
                user_metrics[user_id].total_requests += record.api_requests or 0
                # Calculate total_tokens from prompt_tokens + completion_tokens
                prompt_tokens = record.prompt_tokens or 0
                completion_tokens = record.completion_tokens or 0
                user_metrics[user_id].total_tokens += int(prompt_tokens + completion_tokens)
                user_metrics[user_id].spend += record.spend or 0.0

        # Convert to list and sort by successful requests (descending)
        results: Final = sorted(
            list(user_metrics.values()),
            key=lambda x: x.successful_requests,
            reverse=True,
        )

        # Apply pagination
        total_count: Final = len(results)
        total_pages: Final = (total_count + page_size - 1) // page_size
        start_idx: Final = (page - 1) * page_size
        end_idx: Final = start_idx + page_size
        paginated_results: Final = results[start_idx:end_idx]

        return PerUserAnalyticsResponse(
            results=paginated_results,
            total_count=total_count,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch per-user analytics: {e}",
        )


class LeaderboardUser(LiteLLMBaseModel):
    """One user's request count over the leaderboard window"""

    model_config = ConfigDict(frozen=True)

    user_id: str
    user_email: str | None = None
    request_count: int


class LeaderboardResponse(LiteLLMBaseModel):
    """Response for the user leaderboard, sorted by request count"""

    model_config = ConfigDict(frozen=True)

    results: list[LeaderboardUser]
    total_count: int


def _sum_by_user(
    rows: Sequence[_ApiKeyRequestCountRow],
    api_key_to_user_id: Mapping[str, str],
) -> Mapping[str, int]:
    """Total requests per user, summing every key that user owns."""
    pairs: Final = sorted(
        (api_key_to_user_id[row.api_key], int(row.request_count or 0))
        for row in rows
        if row.api_key in api_key_to_user_id
    )
    return MappingProxyType({user_id: sum(count for _, count in group) for user_id, group in groupby(pairs, key=itemgetter(0))})


@router.get(
    "/user/analytics/leaderboard",
    response_model=LeaderboardResponse,
    tags=["user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_user_leaderboard(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: Annotated[
        str | None,
        Query(description="Start date in YYYY-MM-DD format (defaults to 7 days ago)"),
    ] = None,
    end_date: Annotated[
        str | None,
        Query(description="End date in YYYY-MM-DD format (defaults to today)"),
    ] = None,
    custom_llm_provider: Annotated[
        str | None,
        Query(description="Filter by custom LLM provider (e.g., 'hosted_vllm') (optional)"),
    ] = None,
    team_id: Annotated[
        str | None,
        Query(description="Filter by team ID (optional)"),
    ] = None,
) -> LeaderboardResponse:
    """
    Get every user who made requests in the window, most requests first.

    Requests are counted per user, summing across every key that user owns. The whole
    ranked list is returned, because the dashboard paginates and searches it client side.
    """
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=team_id)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        start_date_str, end_date_str = _date_range(start_date, end_date, LEADERBOARD_DAYS)
        # The spend query stays team-blind because the team narrows the key→user lookup below, which
        # avoids joining VerificationToken into a per-key rollup.
        provider_clause, provider_params = _provider_and_team_filters(custom_llm_provider, None, 2)
        params: Final = [start_date_str, end_date_str, *provider_params]
        where_clause: Final = "WHERE dts.date >= $1 AND dts.date < $2 AND dts.api_key IS NOT NULL" + provider_clause

        sql_query: Final = f"""
        SELECT
            dts.api_key,
            SUM(dts.api_requests) AS request_count
        FROM "LiteLLM_DailyTagSpend" dts
        {where_clause}
        GROUP BY dts.api_key
        """
        rows: Final = _API_KEY_REQUEST_COUNT_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))
        api_keys: Final = sorted({row.api_key for row in rows})
        if not api_keys:
            return LeaderboardResponse(results=[], total_count=0)

        api_key_records: Final = await _typed_table(VerificationTokenRepository(prisma_client)).find_many(
            where={"token": {"in": api_keys}, "team_id": team_id} if team_id is not None else {"token": {"in": api_keys}}
        )
        api_key_to_user_id: Final = {
            record.token: record.user_id for record in api_key_records if record.token and record.user_id
        }
        counts: Final = _sum_by_user(rows, api_key_to_user_id)
        if not counts:
            return LeaderboardResponse(results=[], total_count=0)

        user_records: Final = await _typed_table(UserRepository(prisma_client)).find_many(
            where={"user_id": {"in": sorted(counts)}}
        )
        emails: Final = {record.user_id: record.user_email for record in user_records}

        ranked: Final = sorted(counts.items(), key=itemgetter(1), reverse=True)
        return LeaderboardResponse(
            results=[
                LeaderboardUser(user_id=user_id, user_email=emails.get(user_id), request_count=count)
                for user_id, count in ranked
            ],
            total_count=len(ranked),
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format, use YYYY-MM-DD: {e}",
        )
    except Exception as e:  # noqa: BLE001  # mirrors the sibling endpoints, which map any query failure to a 500
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch user leaderboard: {e}",
        )


_USER_ACTIVITY_WHERE: Final = 'WHERE dts.date >= $1 AND dts.date < $2 AND vt.user_id IS NOT NULL'


def _user_activity_params(
    start_date: str | None,
    end_date: str | None,
    default_days: int,
    custom_llm_provider: str | None,
    team_id: str | None,
) -> tuple[str, tuple[str, ...]]:
    start_date_str, end_date_str = _date_range(start_date, end_date, default_days)
    provider_clause, provider_params = _provider_and_team_filters(custom_llm_provider, team_id, 2)
    where_clause: Final = _USER_ACTIVITY_WHERE + provider_clause
    return where_clause, (start_date_str, end_date_str, *provider_params)


async def _user_activity_results(
    prisma_client: "PrismaClient", sql_query: str, params: Sequence[str]
) -> UserActiveUsersResponse:
    rows: Final = _ACTIVE_USER_COUNT_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))
    return UserActiveUsersResponse(
        results=[
            UserActiveUsersItem(
                active_users=row.active_users,
                date=row.date.strip(),
                period_start=row.period_start,
                period_end=row.period_end,
            )
            for row in rows
        ]
    )


@router.get(
    "/user/dau",
    response_model=UserActiveUsersResponse,
    tags=["user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_user_count_daily_active_users(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    start_date: Annotated[
        str | None,
        Query(description="Start date in YYYY-MM-DD format (defaults to 7 days ago)"),
    ] = None,
    end_date: Annotated[
        str | None,
        Query(description="End date in YYYY-MM-DD format (defaults to today)"),
    ] = None,
    custom_llm_provider: Annotated[
        str | None,
        Query(description="Filter by custom LLM provider (e.g., 'hosted_vllm') (optional)"),
    ] = None,
    team_id: Annotated[
        str | None,
        Query(description="Filter by team ID (optional)"),
    ] = None,
) -> UserActiveUsersResponse:
    """
    Distinct users per day, across every user agent tag.

    /tag/dau counts distinct users per tag, so a user active under two tags in one day is
    counted twice. This endpoint answers how many people used the proxy, not how many tag rows.
    """
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=team_id)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        where_clause, params = _user_activity_params(start_date, end_date, MAX_DAYS, custom_llm_provider, team_id)
        sql_query: Final = f"""
        SELECT
            dts.date,
            COUNT(DISTINCT vt.user_id) as active_users
        FROM "LiteLLM_DailyTagSpend" dts
        INNER JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
        {where_clause}
        GROUP BY dts.date
        ORDER BY dts.date DESC
        """
        return await _user_activity_results(prisma_client, sql_query, params)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format, use YYYY-MM-DD: {e}",
        )
    except Exception as e:  # noqa: BLE001  # mirrors the sibling endpoints, which map any query failure to a 500
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch user DAU analytics: {e}",
        )


@router.get(
    "/user/wau",
    response_model=UserActiveUsersResponse,
    tags=["user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_user_count_weekly_active_users(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    custom_llm_provider: Annotated[
        str | None,
        Query(description="Filter by custom LLM provider (e.g., 'hosted_vllm') (optional)"),
    ] = None,
    team_id: Annotated[
        str | None,
        Query(description="Filter by team ID (optional)"),
    ] = None,
) -> UserActiveUsersResponse:
    """Distinct users per week for the last {MAX_WEEKS} weeks, across every user agent tag."""
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=team_id)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        where_clause, params = _user_activity_params(None, None, MAX_WEEKS * 7 - 1, custom_llm_provider, team_id)
        end_date: Final = params[1]
        sql_query: Final = f"""
        WITH weekly_data AS (
            SELECT
                dts.date,
                vt.user_id,
                FLOOR((DATE '{end_date}' - dts.date::date) / 7) as week_offset
            FROM "LiteLLM_DailyTagSpend" dts
            INNER JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
            {where_clause}
        )
        SELECT
            COUNT(DISTINCT user_id) as active_users,
            'Week ' || ({MAX_WEEKS} - week_offset)::text || ' (' ||
            TO_CHAR(DATE '{end_date}' - (week_offset * 7 || ' days')::interval - '6 days'::interval, 'Mon DD') || ')' as date,
            (DATE '{end_date}' - (week_offset * 7 || ' days')::interval - '6 days'::interval)::text as period_start,
            (DATE '{end_date}' - (week_offset * 7 || ' days')::interval)::text as period_end,
            week_offset
        FROM weekly_data
        WHERE week_offset < {MAX_WEEKS}
        GROUP BY week_offset
        ORDER BY week_offset DESC
        """
        return await _user_activity_results(prisma_client, sql_query, params)

    except Exception as e:  # noqa: BLE001  # mirrors the sibling endpoints, which map any query failure to a 500
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch user WAU analytics: {e}",
        )


@router.get(
    "/user/mau",
    response_model=UserActiveUsersResponse,
    tags=["user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_user_count_monthly_active_users(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    months: Annotated[
        int,
        Query(ge=1, le=12, description="Number of months to show (1-12)"),
    ] = MAX_MONTHS,
    custom_llm_provider: Annotated[
        str | None,
        Query(description="Filter by custom LLM provider (e.g., 'hosted_vllm') (optional)"),
    ] = None,
    team_id: Annotated[
        str | None,
        Query(description="Filter by team ID (optional)"),
    ] = None,
) -> UserActiveUsersResponse:
    """Distinct users per month for the last N months, across every user agent tag."""
    await _assert_caller_can_view_analytics(user_api_key_dict, team_id=team_id)
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        where_clause, params = _user_activity_params(None, None, months * 30 - 1, custom_llm_provider, team_id)
        end_date: Final = params[1]
        sql_query: Final = f"""
        WITH monthly_data AS (
            SELECT
                dts.date,
                vt.user_id,
                FLOOR((DATE '{end_date}' - dts.date::date) / 30) as month_offset
            FROM "LiteLLM_DailyTagSpend" dts
            INNER JOIN "LiteLLM_VerificationToken" vt ON dts.api_key = vt.token
            {where_clause}
        )
        SELECT
            COUNT(DISTINCT user_id) as active_users,
            TO_CHAR(DATE '{end_date}' - (month_offset * 30 || ' days')::interval - '29 days'::interval, 'Mon YYYY') as date,
            (DATE '{end_date}' - (month_offset * 30 || ' days')::interval - '29 days'::interval)::text as period_start,
            (DATE '{end_date}' - (month_offset * 30 || ' days')::interval)::text as period_end,
            month_offset
        FROM monthly_data
        WHERE month_offset < {months}
        GROUP BY month_offset
        ORDER BY month_offset DESC
        """
        return await _user_activity_results(prisma_client, sql_query, params)

    except Exception as e:  # noqa: BLE001  # mirrors the sibling endpoints, which map any query failure to a 500
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch user MAU analytics: {e}",
        )
