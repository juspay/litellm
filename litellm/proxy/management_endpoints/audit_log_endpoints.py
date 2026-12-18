"""
GET /audit/logs: the audit-log query the grid onboarding app's audit page calls.

Upstream serves the same rows at /audit, behind the enterprise package and with a different
response shape. This route keeps the shape the app reads ({data, total, page, page_size,
total_pages}) and is open to proxy admins only. Stored before and after values are masked
the same way /audit masks them.
"""

from datetime import datetime
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth, masked_audit_log_value
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.repositories.table_repositories import AuditLogRepository

router: Final = APIRouter()


class AuditLogEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    updated_at: datetime
    changed_by: str | None = None
    changed_by_api_key: str | None = None
    action: str
    table_name: str
    object_id: str
    before_value: object = None
    updated_values: object = None


class AuditLogPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[AuditLogEntry, ...]
    total: int
    page: int
    page_size: int
    total_pages: int


def _masked(value: object) -> object:
    return masked_audit_log_value(value) if isinstance(value, str) else value


def _moment(name: str, value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise HTTPException(status_code=400, detail={"error": f"Invalid {name} format: {value}"}) from error


@router.get(
    "/audit/logs",
    tags=["Audit Logs"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=AuditLogPage,
)
async def get_audit_logs(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    action: Annotated[str | None, Query(description="Filter by action: created, updated, deleted")] = None,
    table_name: Annotated[str | None, Query(description="Filter by table name")] = None,
    object_id: Annotated[str | None, Query(description="Filter by object ID")] = None,
    changed_by: Annotated[str | None, Query(description="Filter by who made the change")] = None,
    start_date: Annotated[str | None, Query(description="Earliest change, ISO 8601")] = None,
    end_date: Annotated[str | None, Query(description="Latest change, ISO 8601")] = None,
    page: Annotated[int, Query(ge=1, description="Page number, 1-indexed")] = 1,
    page_size: Annotated[int, Query(ge=1, le=500, description="Records per page")] = 50,
) -> AuditLogPage:
    """Audit-log rows newest first, filtered and paginated, for proxy admins."""
    from litellm.proxy.proxy_server import prisma_client

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(status_code=403, detail={"error": "Only admins can view audit logs."})
    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": CommonProxyErrors.db_not_connected_error.value})
    earliest: Final = _moment("start_date", start_date)
    latest: Final = _moment("end_date", end_date)
    changed_at: Final = {
        **({"gte": earliest} if earliest else {}),
        **({"lte": latest} if latest else {}),
    }
    where: Final = {
        **({"action": action} if action else {}),
        **({"table_name": table_name} if table_name else {}),
        **({"object_id": object_id} if object_id else {}),
        **({"changed_by": changed_by} if changed_by else {}),
        **({"updated_at": changed_at} if changed_at else {}),
    }
    table: Final = AuditLogRepository(prisma_client).table
    total: Final = await table.count(where=where)
    rows: Final = await table.find_many(
        where=where, skip=(page - 1) * page_size, take=page_size, order={"updated_at": "desc"}
    )
    return AuditLogPage(
        data=tuple(
            AuditLogEntry.model_validate(
                {
                    **row.model_dump(),
                    "before_value": _masked(row.before_value),
                    "updated_values": _masked(row.updated_values),
                }
            )
            for row in rows
        ),
        total=total,
        page=page,
        page_size=page_size,
        total_pages=-(-total // page_size),
    )
