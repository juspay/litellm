"""The /service-account/* endpoints over HTTP, against an in-memory database, a fake Slack workspace and a real
OpenPGP key pair. Key minting and team membership are their own endpoints' concern, so they are replaced by
recorders that write the rows those endpoints would."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Final

import httpx
import pytest
import respx
from fastapi import FastAPI, HTTPException

from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints import internal_user_endpoints, key_management_endpoints
from litellm.proxy.management_endpoints.service_account_endpoints import (
    router,
    service_account_key_alias,
    validate_openpgp_public_key,
)
from litellm.redis.stores.auth_cache import AuthObject
from tests.unit.integrations.SlackAlerting.fake_slack import FakeSlack
from tests.unit.proxy._service_account_db import FakePrismaClient
from tests.unit.proxy.management_endpoints.conftest import (
    SERVICE_ACCOUNT_WEBHOOK as _WEBHOOK,
)
from tests.unit.proxy.management_endpoints.conftest import (
    SLACK_OWNER_A as _OWNER_A,
)
from tests.unit.proxy.management_endpoints.conftest import (
    SLACK_OWNER_B as _OWNER_B,
)
from tests.unit.proxy.management_endpoints.conftest import (
    SLACK_REQUESTER as _REQUESTER,
)
from tests.unit.proxy.management_endpoints.openpgp_keys import OpenPgpKeyPair, new_key_pair


@dataclass
class KeyIssuer:
    """Stands in for generate_key_helper_fn: writes the key row it would and hands back the plaintext key."""

    database: FakePrismaClient
    issued: list[str] = field(default_factory=list)  # mutable-ok: records every plaintext key handed out

    async def __call__(  # noqa: PLR0913  # mirrors the keyword arguments the endpoint passes
        self,
        request_type: str,
        user_id: str,
        key_alias: str,
        team_id: str,
        duration: str | None,
        models: Sequence[str],
        max_parallel_requests: int | None,
        rpm_limit: int | None,
        created_by: str,
        updated_by: str,
        allowed_routes: Sequence[str],
        table_name: str,
    ) -> Mapping[str, object]:
        plaintext: Final = f"sk-issued-{len(self.issued) + 1}"
        token: Final = f"token-{len(self.issued) + 1}"
        self.issued.append(plaintext)
        expires: Final = (
            None if duration is None else datetime.now(timezone.utc) + timedelta(seconds=duration_in_seconds(duration))
        )
        self.database.keys.add(
            token=token,
            user_id=user_id,
            team_id=team_id,
            key_alias=key_alias,
            models=models,
            allowed_routes=allowed_routes,
            rpm_limit=rpm_limit,
            max_parallel_requests=max_parallel_requests,
            created_by=created_by,
            expires=expires,
            blocked=False,
        )
        return {"token": plaintext, "token_id": token, "expires": expires}


@dataclass
class TeamRoster:
    members: list[tuple[str, str, str | None]] = field(default_factory=list)  # mutable-ok: records team adds

    async def __call__(
        self, user_id: str, team_id: str, user_api_key_dict: UserAPIKeyAuth, user_email: str | None = None
    ) -> None:
        self.members.append((user_id, team_id, user_email))


@pytest.fixture(scope="module")
def requester_key() -> OpenPgpKeyPair:
    return new_key_pair()


@pytest.fixture
def issuer(service_account_db: FakePrismaClient, monkeypatch: pytest.MonkeyPatch) -> KeyIssuer:
    recorder: Final = KeyIssuer(database=service_account_db)
    monkeypatch.setattr(key_management_endpoints, "generate_key_helper_fn", recorder)
    return recorder


@pytest.fixture
def roster(monkeypatch: pytest.MonkeyPatch) -> TeamRoster:
    recorder: Final = TeamRoster()
    monkeypatch.setattr(internal_user_endpoints, "_add_user_to_team", recorder)
    return recorder


class Caller:
    """The authenticated principal the test app resolves user_api_key_auth to; a test may switch it."""

    key: UserAPIKeyAuth = UserAPIKeyAuth(user_id="approver", user_role=LitellmUserRoles.PROXY_ADMIN)


@pytest.fixture
def caller() -> type[Caller]:
    Caller.key = UserAPIKeyAuth(user_id="approver", user_role=LitellmUserRoles.PROXY_ADMIN)
    return Caller


@pytest.fixture
async def client(
    service_account_db: FakePrismaClient, issuer: KeyIssuer, roster: TeamRoster, slack: FakeSlack, caller: type[Caller]
) -> AsyncIterator[httpx.AsyncClient]:
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller.key
    for user_id, email in (("requester", _REQUESTER), ("owner-a", _OWNER_A), ("owner-b", _OWNER_B)):
        service_account_db.users.add(user_id=user_id, user_email=email)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as http:
        yield http


def _file_creation_request(
    database: FakePrismaClient,
    public_key: str | None,
    **fields: object,  # kwargs-ok: overrides of any column of the filed request
) -> None:
    database.users.add(user_id="sa-1", user_email="filed-by-grid@juspay.in")
    database.accounts.add(
        **{
            "user_id": "sa-1",
            "owner_ids": ["owner-a", "owner-b"],
            "name": "Batch Runner",
            "requested_models": ["gpt-4o"],
            "use_case": "nightly batch",
            "requested_rpm_limit": 150,
            "requested_parallel_requests_limit": 10,
            "public_key": public_key,
            "requester": "requester",
            **fields,
        }
    )


def _state(database: FakePrismaClient, user_id: str = "sa-1") -> tuple[bool, bool] | None:
    account: Final = database.accounts.get(user_id)
    return None if account is None else (account.is_active, account.is_key_rotation_requested)


def _all_slack_text(slack: FakeSlack) -> str:
    return "\n".join([text for _, text in slack.texts] + [str(upload["initial_comment"]) for upload in slack.files])


@pytest.mark.asyncio
async def test_creation_approval_returns_the_key_encrypted_to_the_requester_and_activates_the_account(
    client: httpx.AsyncClient,
    service_account_db: FakePrismaClient,
    issuer: KeyIssuer,
    roster: TeamRoster,
    slack: FakeSlack,
    requester_key: OpenPgpKeyPair,
) -> None:
    _file_creation_request(service_account_db, requester_key.public)

    response: Final = await client.post(
        "/service-account/approve", json={"user_id": "sa-1", "duration": "30d", "team_id": "team-1"}
    )

    assert response.status_code == 200
    body: Final = response.json()
    assert body["key"].startswith("-----BEGIN PGP MESSAGE-----")
    assert requester_key.decrypt(body["key"]) == issuer.issued[0]
    assert body["key_id"] == "token-1"
    key: Final = service_account_db.keys.get(body["key_id"])
    assert key is not None
    assert (key.key_alias, key.team_id, key.models, key.allowed_routes) == (
        "batch-runner-service-account",
        "team-1",
        ["all-team-models"],
        ["llm_api_routes"],
    )
    assert (key.rpm_limit, key.max_parallel_requests, key.created_by) == (150, 10, "approver")
    assert datetime.fromisoformat(body["expires"]) - datetime.now(timezone.utc) > timedelta(days=29)
    assert _state(service_account_db) == (True, False)
    user: Final = service_account_db.users.get("sa-1")
    assert user is not None
    assert (user.team_id, user.teams, user.models) == ("team-1", ["team-1"], ["no-default-models"])
    assert roster.members == [("sa-1", "team-1", "batch-runner-service-account@juspay.in")]
    assert sorted(upload["channel_id"] for upload in slack.files) == ["D-UA", "D-UB", "D-UR"]
    assert slack.uploads == [body["key"].encode()] * 3
    assert issuer.issued[0] not in _all_slack_text(slack)
    assert "`Service Account creation approved`" in _all_slack_text(slack)
    assert slack.texts == []
    assert user.user_email == "filed-by-grid@juspay.in"


@pytest.mark.asyncio
async def test_creation_approval_applies_the_approvers_edits_before_issuing(
    client: httpx.AsyncClient,
    service_account_db: FakePrismaClient,
    roster: TeamRoster,
    requester_key: OpenPgpKeyPair,
) -> None:
    _file_creation_request(service_account_db, requester_key.public)

    response: Final = await client.post(
        "/service-account/approve",
        json={
            "user_id": "sa-1",
            "duration": "-1",
            "team_id": "team-1",
            "name": "Payments Sync",
            "owner_ids": ["owner-b", "owner-c"],
            "requested_rpm_limit": 20,
            "requested_parallel_requests_limit": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["expires"] is None
    key: Final = service_account_db.keys.get(response.json()["key_id"])
    assert key is not None
    assert (key.key_alias, key.rpm_limit, key.max_parallel_requests, key.expires) == (
        "payments-sync-service-account",
        20,
        2,
        None,
    )
    account: Final = service_account_db.accounts.get("sa-1")
    assert account is not None
    assert (account.name, account.owner_ids, account.use_case) == (
        "Payments Sync",
        ["owner-b", "owner-c"],
        "nightly batch",
    )
    user: Final = service_account_db.users.get("sa-1")
    assert user is not None
    assert user.user_email == "payments-sync-service-account@juspay.in"
    assert roster.members == [("sa-1", "team-1", "payments-sync-service-account@juspay.in")]


@pytest.mark.asyncio
@pytest.mark.parametrize("never", ["-1", ""])
@pytest.mark.asyncio
async def test_a_never_expiring_duration_issues_a_key_without_expiry(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, requester_key: OpenPgpKeyPair, never: str
) -> None:
    _file_creation_request(service_account_db, requester_key.public)

    response: Final = await client.post(
        "/service-account/approve", json={"user_id": "sa-1", "duration": never, "team_id": "team-1"}
    )

    assert response.status_code == 200
    assert response.json()["expires"] is None


@pytest.mark.asyncio
async def test_a_one_year_duration_issues_a_key_valid_for_365_days(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, requester_key: OpenPgpKeyPair
) -> None:
    _file_creation_request(service_account_db, requester_key.public)

    response: Final = await client.post(
        "/service-account/approve", json={"user_id": "sa-1", "duration": "1y", "team_id": "team-1"}
    )

    assert response.status_code == 200
    lifetime: Final = datetime.fromisoformat(response.json()["expires"]) - datetime.now(timezone.utc)
    assert timedelta(days=364) < lifetime <= timedelta(days=365)


@pytest.mark.parametrize(
    ("request_fields", "public_key_on_file", "status", "detail"),
    [
        ({"team_id": "team-1", "owner_ids": ["owner-a"]}, True, 400, "at least 2 owners"),
        ({}, True, 400, "team_id is required"),
        ({"team_id": "team-1", "duration": "soon"}, True, 400, "Invalid duration 'soon'"),
        ({"team_id": "team-1"}, False, 500, "no GPG public key on file"),
    ],
)
@pytest.mark.asyncio
async def test_a_creation_approval_that_cannot_proceed_issues_no_key(
    client: httpx.AsyncClient,
    service_account_db: FakePrismaClient,
    issuer: KeyIssuer,
    requester_key: OpenPgpKeyPair,
    request_fields: Mapping[str, object],
    public_key_on_file: bool,
    status: int,
    detail: str,
) -> None:
    _file_creation_request(service_account_db, requester_key.public if public_key_on_file else None)

    response: Final = await client.post(
        "/service-account/approve", json={"user_id": "sa-1", "duration": "30d", **request_fields}
    )

    assert response.status_code == status
    assert detail in response.text
    assert issuer.issued == []
    assert _state(service_account_db) == (False, False)
    account: Final = service_account_db.accounts.get("sa-1")
    assert account is not None
    assert account.owner_ids == ["owner-a", "owner-b"]


@pytest.mark.asyncio
async def test_a_key_that_cannot_be_encrypted_is_blocked_and_the_request_stays_pending(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, issuer: KeyIssuer, slack: FakeSlack
) -> None:
    unusable: Final = "-----BEGIN PGP PUBLIC KEY BLOCK-----\nnot a key\n-----END PGP PUBLIC KEY BLOCK-----"
    _file_creation_request(service_account_db, unusable)

    response: Final = await client.post(
        "/service-account/approve", json={"user_id": "sa-1", "duration": "30d", "team_id": "team-1"}
    )

    assert response.status_code == 500
    assert "re-export a valid public key" in response.text
    assert issuer.issued[0] not in response.text
    issued_key: Final = service_account_db.keys.get("token-1")
    assert issued_key is not None
    assert issued_key.blocked is True
    assert _state(service_account_db) == (False, False)
    assert slack.files == []


@pytest.mark.asyncio
async def test_rotation_approval_extends_the_current_key_without_minting_one(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, issuer: KeyIssuer, slack: FakeSlack
) -> None:
    _file_creation_request(service_account_db, None, is_active=True, is_key_rotation_requested=True)
    service_account_db.keys.add(token="old", user_id="sa-1", blocked=True, expires=None)
    service_account_db.keys.add(
        token="current", user_id="sa-1", blocked=False, expires=datetime(2026, 1, 1, tzinfo=timezone.utc)
    )

    proxy_server.user_api_key_cache.set_local(AuthObject.virtual_key("current"), {"token": "current"}, None)

    response: Final = await client.post("/service-account/approve", json={"user_id": "sa-1", "duration": "90d"})

    assert response.status_code == 200
    body: Final = response.json()
    assert (body["key"], body["key_id"]) == ("", "current")
    current: Final = service_account_db.keys.get("current")
    assert current is not None
    assert current.expires == datetime.fromisoformat(body["expires"])
    assert current.expires - datetime.now(timezone.utc) > timedelta(days=89)
    assert current.settings_updated_at is not None
    assert proxy_server.user_api_key_cache.get_local(AuthObject.virtual_key("current")) is None
    assert issuer.issued == []
    assert _state(service_account_db) == (True, False)
    assert "`Service Account rotation approved`" in _all_slack_text(slack)
    assert f"Key expiry extended to: {current.expires}" in _all_slack_text(slack)


@pytest.mark.asyncio
async def test_rotation_approval_without_a_key_to_extend_is_refused(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient
) -> None:
    _file_creation_request(service_account_db, None, is_active=True, is_key_rotation_requested=True)

    response: Final = await client.post("/service-account/approve", json={"user_id": "sa-1", "duration": "90d"})

    assert response.status_code == 400
    assert _state(service_account_db) == (True, True)


@pytest.mark.parametrize("path", ["/service-account/approve", "/service-account/reject"])
@pytest.mark.asyncio
async def test_an_account_waiting_on_no_request_cannot_be_approved_or_rejected(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, path: str
) -> None:
    _file_creation_request(service_account_db, None, is_active=True)

    response: Final = await client.post(path, json={"user_id": "sa-1", "duration": "30d", "team_id": "team-1"})

    assert response.status_code == 409
    assert _state(service_account_db) == (True, False)


@pytest.mark.parametrize("path", ["/service-account/approve", "/service-account/reject"])
@pytest.mark.asyncio
async def test_an_unknown_account_is_not_found(client: httpx.AsyncClient, path: str) -> None:
    response: Final = await client.post(path, json={"user_id": "nobody", "duration": "30d"})

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_rejecting_a_creation_request_deletes_the_account_and_its_user(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, slack: FakeSlack, respx_mock: respx.MockRouter
) -> None:
    webhook: Final = respx_mock.post(_WEBHOOK).mock(return_value=httpx.Response(200, text="ok"))
    _file_creation_request(service_account_db, None)

    response: Final = await client.post("/service-account/reject", json={"user_id": "sa-1", "reason": "duplicate"})
    await proxy_server.proxy_logging_obj.slack_alerting_instance.flush_queue()

    assert response.json() == {"success": True, "user_id": "sa-1"}
    assert service_account_db.accounts.get("sa-1") is None
    assert service_account_db.users.get("sa-1") is None
    assert sorted(channel for channel, _ in slack.texts) == ["D-UA", "D-UB", "D-UR"]
    assert "`Service Account creation rejected`" in _all_slack_text(slack)
    assert "Reason: duplicate" in _all_slack_text(slack)
    assert webhook.call_count == 0


@pytest.mark.asyncio
async def test_rejecting_a_rotation_keeps_the_account_and_its_key(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, slack: FakeSlack
) -> None:
    _file_creation_request(service_account_db, None, is_active=True, is_key_rotation_requested=True)
    service_account_db.keys.add(token="current", user_id="sa-1", blocked=False)

    response: Final = await client.post("/service-account/reject", json={"user_id": "sa-1"})

    assert response.status_code == 200
    assert _state(service_account_db) == (True, False)
    current: Final = service_account_db.keys.get("current")
    assert current is not None
    assert current.blocked is False
    assert "`Service Account rotation rejected`" in _all_slack_text(slack)
    assert "Reason:" not in _all_slack_text(slack)


@pytest.mark.asyncio
async def test_an_owner_files_a_rotation_request(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, slack: FakeSlack
) -> None:
    _file_creation_request(service_account_db, None, is_active=True)

    response: Final = await client.post(
        "/service-account/request-rotation", json={"user_id": "sa-1", "requested_by_user_id": "owner-b"}
    )

    assert response.json() == {"success": True, "user_id": "sa-1"}
    assert _state(service_account_db) == (True, True)
    text: Final = _all_slack_text(slack)
    assert "`Service Account rotation requested`" in text
    assert f"Requester: {_OWNER_B}" in text
    assert "Status: Rotation requested" in text


@pytest.mark.parametrize(
    ("flags", "requested_by", "status"),
    [
        ({"is_active": True}, "requester", 403),
        ({"is_active": True, "is_key_rotation_requested": True}, "owner-a", 409),
        ({"is_active": False}, "owner-a", 409),
    ],
)
@pytest.mark.asyncio
async def test_a_rotation_request_is_refused_from_a_non_owner_or_for_an_account_not_active(
    client: httpx.AsyncClient,
    service_account_db: FakePrismaClient,
    slack: FakeSlack,
    flags: Mapping[str, bool],
    requested_by: str,
    status: int,
) -> None:
    _file_creation_request(service_account_db, None, **flags)
    before: Final = _state(service_account_db)

    response: Final = await client.post(
        "/service-account/request-rotation", json={"user_id": "sa-1", "requested_by_user_id": requested_by}
    )

    assert response.status_code == status
    assert _state(service_account_db) == before
    assert slack.texts == []


@pytest.mark.asyncio
async def test_listing_returns_the_accounts_in_a_state_with_their_keys(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient
) -> None:
    service_account_db.accounts.add(user_id="active-mine", is_active=True, owner_ids=["owner-a", "owner-b"])
    service_account_db.accounts.add(user_id="active-other", is_active=True, owner_ids=["owner-b", "owner-c"])
    service_account_db.accounts.add(user_id="pending", owner_ids=["owner-a", "owner-b"])
    service_account_db.accounts.add(user_id="rotating", is_active=True, is_key_rotation_requested=True)
    service_account_db.keys.add(token="k1", user_id="active-mine", key_alias="mine-service-account", blocked=False)

    mine: Final = await client.get("/service-account/list", params={"status": "my_keys", "owner_user_id": "owner-a"})
    pending: Final = await client.get("/service-account/list", params={"status": "creation_requests"})
    rotating: Final = await client.get("/service-account/list", params={"status": "rotation_requests"})
    every_active: Final = await client.get("/service-account/list")

    assert [account["user_id"] for account in mine.json()["service_accounts"]] == ["active-mine"]
    assert [key["token"] for key in mine.json()["service_accounts"][0]["keys"]] == ["k1"]
    assert mine.json()["service_accounts"][0]["keys"][0]["key_alias"] == "mine-service-account"
    assert [account["user_id"] for account in pending.json()["service_accounts"]] == ["pending"]
    assert [account["user_id"] for account in rotating.json()["service_accounts"]] == ["rotating"]
    assert [account["user_id"] for account in every_active.json()["service_accounts"]] == [
        "active-mine",
        "active-other",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["creation_requests", "rotation_requests"])
async def test_only_proxy_admins_list_the_request_queues(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, caller: type[Caller], status: str
) -> None:
    service_account_db.accounts.add(user_id="pending", owner_ids=["owner-a"])
    service_account_db.accounts.add(user_id="rotating", is_active=True, is_key_rotation_requested=True)
    caller.key = UserAPIKeyAuth(user_id="owner-a", user_role=LitellmUserRoles.INTERNAL_USER)

    refused: Final = await client.get("/service-account/list", params={"status": status})
    caller.key = UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    allowed: Final = await client.get("/service-account/list", params={"status": status})

    assert refused.status_code == 403
    assert allowed.status_code == 200
    assert len(allowed.json()["service_accounts"]) == 1


@pytest.mark.asyncio
async def test_any_other_caller_lists_only_the_active_accounts_they_own(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, caller: type[Caller]
) -> None:
    service_account_db.accounts.add(user_id="active-mine", is_active=True, owner_ids=["owner-a"])
    service_account_db.accounts.add(user_id="active-other", is_active=True, owner_ids=["owner-c"])
    caller.key = UserAPIKeyAuth(user_id="owner-a", user_role=LitellmUserRoles.INTERNAL_USER)

    unfiltered: Final = await client.get("/service-account/list")
    someone_elses: Final = await client.get("/service-account/list", params={"owner_user_id": "owner-c"})
    caller.key = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)
    anonymous: Final = await client.get("/service-account/list")

    assert [account["user_id"] for account in unfiltered.json()["service_accounts"]] == ["active-mine"]
    assert [account["user_id"] for account in someone_elses.json()["service_accounts"]] == ["active-mine"]
    assert anonymous.json() == {"service_accounts": []}


@pytest.mark.asyncio
async def test_listing_an_unknown_state_is_a_validation_error(client: httpx.AsyncClient) -> None:
    response: Final = await client.get("/service-account/list", params={"status": "everything"})

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_without_a_bot_token_notices_go_to_the_service_account_alert_channel(
    client: httpx.AsyncClient,
    service_account_db: FakePrismaClient,
    slack: FakeSlack,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SLACK_BOT_TOKEN")
    webhook: Final = respx_mock.post(_WEBHOOK).mock(return_value=httpx.Response(200, text="ok"))
    _file_creation_request(service_account_db, None)

    await client.post("/service-account/reject", json={"user_id": "sa-1"})
    await proxy_server.proxy_logging_obj.slack_alerting_instance.flush_queue()

    assert slack.texts == []
    assert webhook.call_count == 1
    assert "`Service Account creation rejected`" in webhook.calls[0].request.content.decode()


@pytest.mark.parametrize("slack_users", [{}])
@pytest.mark.asyncio
async def test_when_no_recipient_is_on_slack_the_notice_goes_to_the_alert_channel(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, respx_mock: respx.MockRouter
) -> None:
    webhook: Final = respx_mock.post(_WEBHOOK).mock(return_value=httpx.Response(200, text="ok"))
    _file_creation_request(service_account_db, None)

    await client.post("/service-account/reject", json={"user_id": "sa-1"})
    await proxy_server.proxy_logging_obj.slack_alerting_instance.flush_queue()

    assert webhook.call_count == 1


@pytest.mark.parametrize(
    "route",
    [
        "/service-account/list",
        "/service-account/approve",
        "/service-account/reject",
        "/service-account/request-rotation",
    ],
)
def test_service_account_routes_are_refused_to_an_internal_user(route: str) -> None:
    caller: Final = UserAPIKeyAuth(user_id="someone", user_role=LitellmUserRoles.INTERNAL_USER)

    with pytest.raises(Exception, match="Only proxy admin"):
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=None,
            _user_role=LitellmUserRoles.INTERNAL_USER.value,
            route=route,
            request=None,  # pyright: ignore[reportArgumentType]  # no request body is read for a management route
            valid_token=caller,
            request_data={},
        )


@pytest.mark.parametrize("slack_refusals", [frozenset({"files.completeUploadExternal"})])
@pytest.mark.asyncio
async def test_a_failed_file_upload_sends_the_encrypted_key_inline_instead(
    client: httpx.AsyncClient,
    service_account_db: FakePrismaClient,
    issuer: KeyIssuer,
    slack: FakeSlack,
    requester_key: OpenPgpKeyPair,
) -> None:
    _file_creation_request(service_account_db, requester_key.public)

    response: Final = await client.post(
        "/service-account/approve", json={"user_id": "sa-1", "duration": "30d", "team_id": "team-1"}
    )

    assert response.status_code == 200
    assert sorted(channel for channel, _ in slack.texts) == ["D-UA", "D-UB", "D-UR"]
    assert all(f"```\n{response.json()['key']}\n```" in text for _, text in slack.texts)
    assert issuer.issued[0] not in _all_slack_text(slack)


@pytest.mark.asyncio
async def test_a_notice_lists_the_account_details_the_owners_need(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, slack: FakeSlack
) -> None:
    _file_creation_request(
        service_account_db,
        "-----BEGIN PGP PUBLIC KEY BLOCK-----",
        is_active=True,
        use_case="nightly\n  batch",
        requested_models=["gpt-4o", "claude"],
        requested_parallel_requests_limit=None,
        owner_ids=["owner-b", "owner-a"],
    )

    await client.post("/service-account/request-rotation", json={"user_id": "sa-1", "requested_by_user_id": "owner-a"})

    assert sorted(channel for channel, _ in slack.texts) == ["D-UA", "D-UB"]
    assert slack.texts[0][1] == "\n".join(
        (
            "`Service Account rotation requested`",
            "Service account details:",
            "Name: Batch Runner",
            "User ID: sa-1",
            "Service account email: batch-runner-service-account@juspay.in",
            "Key alias: batch-runner-service-account",
            f"Requester: {_OWNER_A}",
            f"Owners: {_OWNER_B}, {_OWNER_A}",
            "Use case: nightly batch",
            "Requested models: gpt-4o, claude",
            "Requested RPM limit: 150",
            "Requested parallel requests limit: None",
            "Status: Rotation requested",
            "Active: Yes",
            "Key rotation requested: Yes",
            "GPG public key on file: Yes",
        )
    )


@pytest.mark.parametrize(
    ("name", "alias"),
    [
        ("  Payments--Batch!! Runner ", "payments-batch-runner-service-account"),
        ("-edge-", "edge-service-account"),
        ("!!!", "sa-1-service-account"),
        ("", "sa-1-service-account"),
        (None, "sa-1-service-account"),
    ],
)
def test_the_key_alias_is_a_slug_of_the_name_or_falls_back_to_the_user_id(name: str | None, alias: str) -> None:
    assert service_account_key_alias(name, "sa-1") == alias


@pytest.mark.parametrize(
    ("key", "accepted"),
    [
        ("\n -----BEGIN PGP PUBLIC KEY BLOCK-----\nabc\n-----END PGP PUBLIC KEY BLOCK-----\n", True),
        ("-----BEGIN PGP PUBLIC KEY BLOCK-----\nabc", False),
        ("-----BEGIN PGP PRIVATE KEY BLOCK-----\nabc\n-----END PGP PUBLIC KEY BLOCK-----", False),
        ("", False),
        (None, False),
    ],
)
def test_only_an_armored_public_key_block_is_accepted(key: str | None, accepted: bool) -> None:
    if accepted:
        assert validate_openpgp_public_key(key) == (key or "").strip()
        return
    with pytest.raises(HTTPException) as refused:
        validate_openpgp_public_key(key)
    assert refused.value.status_code == 400


@pytest.mark.parametrize("route", ["/service-account/approve", "/service-account/reject"])
@pytest.mark.parametrize("role", [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY])
@pytest.mark.asyncio
async def test_only_a_proxy_admin_may_approve_or_reject_even_past_the_route_gate(
    client: httpx.AsyncClient,
    service_account_db: FakePrismaClient,
    slack: FakeSlack,
    caller: type[Caller],
    route: str,
    role: LitellmUserRoles,
) -> None:
    """Approving mints key material and rejecting can delete a user row, so the handler checks the role itself
    (fork #308) instead of trusting route allowlists or the grid proxy to keep others out."""
    _file_creation_request(service_account_db, None)
    before: Final = _state(service_account_db)
    caller.key = UserAPIKeyAuth(user_id="owner-a", user_role=role)

    body: Final = {"user_id": "sa-1", "duration": "30d", "team_id": "team-1"} if route.endswith("approve") else {}
    response: Final = await client.post(route, json={"user_id": "sa-1", **body})

    assert response.status_code == 403
    assert _state(service_account_db) == before
    assert slack.texts == []


@pytest.mark.parametrize(
    ("caller_key", "named_requester", "status", "requester_email"),
    [
        pytest.param(UserAPIKeyAuth(user_id="owner-a"), "owner-b", 200, _OWNER_A, id="an-owner-files-as-themselves"),
        pytest.param(UserAPIKeyAuth(user_id="requester"), "owner-a", 403, None, id="a-non-owner-cannot-name-an-owner"),
        pytest.param(
            UserAPIKeyAuth(user_id="approver", user_role=LitellmUserRoles.PROXY_ADMIN),
            "owner-b",
            200,
            _OWNER_B,
            id="a-proxy-admin-files-for-a-named-owner",
        ),
        pytest.param(
            UserAPIKeyAuth(user_id="approver", user_role=LitellmUserRoles.PROXY_ADMIN),
            "requester",
            403,
            None,
            id="a-proxy-admin-cannot-file-for-a-non-owner",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_rotation_request_is_filed_by_the_authenticated_caller_not_the_request_body(
    client: httpx.AsyncClient,
    service_account_db: FakePrismaClient,
    slack: FakeSlack,
    caller: type[Caller],
    caller_key: UserAPIKeyAuth,
    named_requester: str,
    status: int,
    requester_email: str | None,
) -> None:
    _file_creation_request(service_account_db, None, is_active=True)
    caller.key = caller_key

    response: Final = await client.post(
        "/service-account/request-rotation", json={"user_id": "sa-1", "requested_by_user_id": named_requester}
    )

    assert response.status_code == status
    assert _state(service_account_db) == ((True, True) if status == 200 else (True, False))
    if requester_email is not None:
        assert f"Requester: {requester_email}" in _all_slack_text(slack)


@pytest.mark.parametrize(
    ("caller_key", "requester"),
    [
        pytest.param(UserAPIKeyAuth(user_id="owner-a"), "owner-a", id="a-non-admin-files-as-themselves"),
        pytest.param(
            UserAPIKeyAuth(user_id="approver", user_role=LitellmUserRoles.PROXY_ADMIN),
            "owner-b",
            id="a-proxy-admin-files-for-the-named-requester",
        ),
    ],
)
def test_only_a_proxy_admin_names_the_requester_of_a_creation_request(
    caller_key: UserAPIKeyAuth, requester: str, requester_key: OpenPgpKeyPair
) -> None:
    from litellm.proxy.management_endpoints.service_account_endpoints import service_account_request
    from litellm.types.proxy.management_endpoints.user_requests import NewUserRequest

    filed: Final = service_account_request(
        NewUserRequest(
            is_service_account=True,
            owner_ids=("owner-a", "owner-b"),
            requester="owner-b",
            public_key=requester_key.public,
        ),
        caller_key,
    )

    assert filed is not None
    assert filed.requester == requester


@pytest.mark.asyncio
async def test_an_admin_cannot_approve_a_request_they_filed(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, caller: type[Caller], requester_key: OpenPgpKeyPair
) -> None:
    _file_creation_request(service_account_db, requester_key.public)
    caller.key = UserAPIKeyAuth(user_id="requester", user_role=LitellmUserRoles.PROXY_ADMIN)

    response: Final = await client.post(
        "/service-account/approve", json={"user_id": "sa-1", "duration": "30d", "team_id": "team-1"}
    )

    assert response.status_code == 403
    assert "Separation of duties" in response.text
    assert _state(service_account_db) == (False, False)


@pytest.mark.parametrize(
    ("approver", "status", "state"),
    [
        pytest.param(
            UserAPIKeyAuth(user_id="approver", user_role=LitellmUserRoles.PROXY_ADMIN),
            403,
            (False, False),
            id="an-admin-is-refused",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key=LITELLM_PROXY_MASTER_KEY_ALIAS, user_role=LitellmUserRoles.PROXY_ADMIN),
            200,
            (True, False),
            id="the-master-key-may-approve",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_request_without_a_recorded_requester_needs_the_master_key(
    client: httpx.AsyncClient,
    service_account_db: FakePrismaClient,
    caller: type[Caller],
    requester_key: OpenPgpKeyPair,
    approver: UserAPIKeyAuth,
    status: int,
    state: tuple[bool, bool],
) -> None:
    _file_creation_request(service_account_db, requester_key.public, requester=None)
    caller.key = approver

    response: Final = await client.post(
        "/service-account/approve", json={"user_id": "sa-1", "duration": "30d", "team_id": "team-1"}
    )

    assert response.status_code == status
    assert _state(service_account_db) == state


@pytest.mark.asyncio
async def test_a_rotation_records_who_asked_so_they_cannot_approve_it(
    client: httpx.AsyncClient, service_account_db: FakePrismaClient, caller: type[Caller]
) -> None:
    _file_creation_request(service_account_db, None, is_active=True)
    caller.key = UserAPIKeyAuth(user_id="owner-b", user_role=LitellmUserRoles.PROXY_ADMIN)

    filed: Final = await client.post(
        "/service-account/request-rotation", json={"user_id": "sa-1", "requested_by_user_id": "owner-b"}
    )
    approved: Final = await client.post("/service-account/approve", json={"user_id": "sa-1", "duration": "30d"})

    assert filed.status_code == 200
    account: Final = service_account_db.accounts.get("sa-1")
    assert account is not None
    assert account.requester == "owner-b"
    assert approved.status_code == 403
    assert _state(service_account_db) == (True, True)
