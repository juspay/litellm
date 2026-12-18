import json
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final

import httpx
import pytest
from fastapi import FastAPI

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.audit_log_endpoints import router
from tests.unit.proxy._service_account_db import Table

_START: Final = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.fixture
def audit_log(monkeypatch: pytest.MonkeyPatch) -> Table:
    table: Final = Table(key="id")
    for index, (action, table_name) in enumerate(
        (("created", "LiteLLM_VerificationToken"), ("updated", "LiteLLM_TeamTable"), ("deleted", "LiteLLM_TeamTable"))
    ):
        table.add(
            id=f"log-{index}",
            updated_at=_START + timedelta(days=index),
            changed_by=f"admin-{index}",
            changed_by_api_key="hashed",
            action=action,
            table_name=table_name,
            object_id=f"object-{index}",
            before_value=json.dumps({"api_key": "sk-before-0123456789"}),
            updated_values=json.dumps({"api_key": "sk-1234567890abcdef"}),
        )
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_auditlog=table)))
    return table


def _client(role: LitellmUserRoles) -> httpx.AsyncClient:
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="caller", user_role=role)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")


@pytest.fixture
async def admin(audit_log: Table) -> AsyncIterator[httpx.AsyncClient]:
    async with _client(LitellmUserRoles.PROXY_ADMIN) as http:
        yield http


@pytest.mark.asyncio
async def test_audit_logs_come_newest_first_in_the_shape_the_onboarding_app_reads(admin: httpx.AsyncClient) -> None:
    response: Final = await admin.get("/audit/logs", params={"page_size": 2})

    body: Final = response.json()
    assert (body["total"], body["page"], body["page_size"], body["total_pages"]) == (3, 1, 2, 2)
    assert [entry["id"] for entry in body["data"]] == ["log-2", "log-1"]
    assert body["data"][0]["action"] == "deleted"
    second_page: Final = (await admin.get("/audit/logs", params={"page_size": 2, "page": 2})).json()
    assert [entry["id"] for entry in second_page["data"]] == ["log-0"]


@pytest.mark.asyncio
async def test_audit_logs_mask_the_keys_stored_in_changed_values(admin: httpx.AsyncClient) -> None:
    body: Final = (await admin.get("/audit/logs")).json()

    assert "sk-1234567890abcdef" not in json.dumps(body)
    assert "sk-before-0123456789" not in json.dumps(body)


@pytest.mark.parametrize(
    ("params", "ids"),
    [
        ({"action": "updated"}, ["log-1"]),
        ({"table_name": "LiteLLM_TeamTable"}, ["log-2", "log-1"]),
        ({"object_id": "object-0"}, ["log-0"]),
        ({"changed_by": "admin-2"}, ["log-2"]),
        ({"start_date": "2026-12-02T00:00:00Z"}, ["log-2", "log-1"]),
        ({"end_date": "2026-12-02T00:00:00+00:00"}, ["log-1", "log-0"]),
    ],
)
@pytest.mark.asyncio
async def test_audit_logs_filter_by_each_field(
    admin: httpx.AsyncClient, params: dict[str, str], ids: list[str]
) -> None:
    body: Final = (await admin.get("/audit/logs", params=params)).json()

    assert [entry["id"] for entry in body["data"]] == ids
    assert body["total"] == len(ids)


@pytest.mark.asyncio
async def test_an_unreadable_date_is_a_bad_request(admin: httpx.AsyncClient) -> None:
    response: Final = await admin.get("/audit/logs", params={"start_date": "yesterday"})

    assert response.status_code == 400
    assert "Invalid start_date format: yesterday" in response.text


@pytest.mark.parametrize("role", [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY])
@pytest.mark.asyncio
async def test_only_proxy_admins_read_audit_logs(audit_log: Table, role: LitellmUserRoles) -> None:
    async with _client(role) as http:
        response: Final = await http.get("/audit/logs")

    assert response.status_code == 403


def test_audit_logs_is_not_shadowed_by_the_audit_entry_route() -> None:
    from litellm.proxy.proxy_server import app

    paths: Final = [path for route in app.routes if (path := getattr(route, "path", "")).startswith("/audit")]

    assert paths.index("/audit/logs") < paths.index("/audit/{id}")
