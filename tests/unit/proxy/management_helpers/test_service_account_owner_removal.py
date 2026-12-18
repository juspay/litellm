import asyncio
import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email import message_from_string
from typing import Final

import boto3
import pytest
from google.oauth2 import id_token

from litellm.proxy import proxy_server
from litellm.proxy.management_helpers import service_account_owner_removal
from litellm.proxy.management_helpers.service_account_owner_removal import (
    KEY_ROTATION_EMAIL_SUBJECT,
    KEY_ROTATION_EMAIL_TASK,
    ShortenedKey,
    key_rotation_email,
    release_service_accounts_of_deleted_users,
    send_email_via_ses,
)
from litellm.redis.stores.auth_cache import AuthObject
from tests.unit.proxy._service_account_db import FakePrismaClient


@dataclass
class SentEmails:
    sent: list[tuple[tuple[str, ...], str, str]] = field(default_factory=list)  # mutable-ok: records each send

    async def __call__(self, receiver_emails: Sequence[str], subject: str, html_body: str) -> None:
        self.sent.append((tuple(receiver_emails), subject, html_body))


@pytest.fixture
def emails(monkeypatch: pytest.MonkeyPatch) -> SentEmails:
    recorder: Final = SentEmails()
    monkeypatch.setattr(service_account_owner_removal, "send_email_via_ses", recorder)
    return recorder


@pytest.fixture
def database(service_account_db: FakePrismaClient) -> FakePrismaClient:
    for user_id in ("leaver", "stayer-a", "stayer-b"):
        service_account_db.users.add(user_id=user_id, user_email=f"{user_id}@example.com")
    service_account_db.users.add(user_id="sa-1", user_email="batch-service-account@juspay.in")
    return service_account_db


async def _release(database: FakePrismaClient, *deleted: str) -> None:
    await release_service_accounts_of_deleted_users(
        prisma_client=database,  # pyright: ignore[reportArgumentType]  # the in-memory database stands in for Prisma
        deleted_user_ids=list(deleted),
        user_api_key_cache=proxy_server.user_api_key_cache,
        proxy_logging_obj=None,
    )
    emails_in_flight: Final = [task for task in asyncio.all_tasks() if task.get_name() == KEY_ROTATION_EMAIL_TASK]
    _ = await asyncio.gather(*emails_in_flight)


def _expiry(database: FakePrismaClient, token: str) -> datetime | None:
    key: Final = database.keys.get(token)
    assert key is not None
    return key.expires


@pytest.mark.asyncio
async def test_a_deleted_co_owner_leaves_the_others_owning_with_keys_expiring_within_a_week(
    database: FakePrismaClient, emails: SentEmails
) -> None:
    now: Final = datetime.now(timezone.utc)
    database.accounts.add(user_id="sa-1", owner_ids=["leaver", "stayer-a", "stayer-b"], is_active=True)
    database.keys.add(token="never-expires", user_id="sa-1", key_alias="batch-service-account", blocked=False)
    database.keys.add(token="expires-later", user_id="sa-1", key_name="sk-...late", expires=now + timedelta(days=30))
    database.keys.add(token="expires-sooner", user_id="sa-1", expires=now + timedelta(days=2))
    database.keys.add(token="blocked", user_id="sa-1", blocked=True)
    database.keys.add(token="expired", user_id="sa-1", expires=now - timedelta(days=1))
    proxy_server.user_api_key_cache.set_local(AuthObject.virtual_key("never-expires"), {"token": "x"}, None)

    await _release(database, "leaver")

    account: Final = database.accounts.get("sa-1")
    assert account is not None
    assert account.owner_ids == ["stayer-a", "stayer-b"]
    week: Final = timedelta(days=7)
    for token in ("never-expires", "expires-later"):
        expiry = _expiry(database, token)  # rebind-ok: one expiry per key checked
        assert expiry is not None
        assert week <= expiry - now < week + timedelta(minutes=1)
    assert _expiry(database, "expires-sooner") == now + timedelta(days=2)
    shortened: Final = database.keys.get("expires-later")
    assert shortened is not None
    assert shortened.settings_updated_at is not None
    assert _expiry(database, "blocked") is None
    assert _expiry(database, "expired") == now - timedelta(days=1)
    unchanged: Final = database.keys.get("blocked")
    assert unchanged is not None
    assert getattr(unchanged, "settings_updated_at", None) is None
    assert proxy_server.user_api_key_cache.get_local(AuthObject.virtual_key("never-expires")) is None
    ((recipients, subject, body),) = emails.sent
    assert recipients == ("stayer-a@example.com", "stayer-b@example.com")
    assert subject == KEY_ROTATION_EMAIL_SUBJECT
    assert "deleted users: leaver@example.com" in body
    assert "<strong>batch-service-account@juspay.in</strong>" in body
    assert body.count("<tr><td>") == 3
    assert "<td>-</td><td>batch-service-account</td>" in body
    assert "<td>sk-...late</td><td>-</td>" in body


@pytest.mark.asyncio
async def test_an_account_left_without_owners_keeps_its_keys_and_emails_nobody(
    database: FakePrismaClient, emails: SentEmails
) -> None:
    database.accounts.add(user_id="sa-1", owner_ids=["leaver", "stayer-a"], is_active=True)
    database.keys.add(token="current", user_id="sa-1", blocked=False)

    await _release(database, "leaver", "stayer-a")

    account: Final = database.accounts.get("sa-1")
    assert account is not None
    assert account.owner_ids == []
    assert _expiry(database, "current") is None
    assert emails.sent == []


@pytest.mark.asyncio
async def test_remaining_owners_without_an_email_still_get_their_keys_shortened(
    service_account_db: FakePrismaClient, emails: SentEmails
) -> None:
    service_account_db.users.add(user_id="no-email")
    service_account_db.accounts.add(user_id="sa-1", owner_ids=["leaver", "no-email"], is_active=True)
    service_account_db.keys.add(token="current", user_id="sa-1", blocked=False)

    await _release(service_account_db, "leaver")

    assert _expiry(service_account_db, "current") is not None
    assert emails.sent == []


@pytest.mark.asyncio
async def test_an_account_with_no_usable_key_only_loses_the_owner(
    database: FakePrismaClient, emails: SentEmails
) -> None:
    database.accounts.add(user_id="sa-1", owner_ids=["leaver", "stayer-a"])

    await _release(database, "leaver")

    account: Final = database.accounts.get("sa-1")
    assert account is not None
    assert account.owner_ids == ["stayer-a"]
    assert emails.sent == []


@pytest.mark.asyncio
async def test_a_deleted_service_account_loses_its_row_and_is_not_treated_as_co_owned(
    database: FakePrismaClient, emails: SentEmails
) -> None:
    database.accounts.add(user_id="sa-1", owner_ids=["leaver", "stayer-a"], is_active=True)
    database.accounts.add(user_id="sa-2", owner_ids=["stayer-a", "stayer-b"], is_active=True)
    database.keys.add(token="sa-1-key", user_id="sa-1", blocked=False)

    await _release(database, "sa-1", "leaver")

    assert [account.user_id for account in database.accounts.rows] == ["sa-2"]
    assert _expiry(database, "sa-1-key") is None
    assert emails.sent == []


@pytest.mark.asyncio
async def test_an_account_co_owned_by_two_deleted_users_is_released_once(
    database: FakePrismaClient, emails: SentEmails
) -> None:
    database.users.add(user_id="leaver-2", user_email="leaver-2@example.com")
    database.accounts.add(user_id="sa-1", owner_ids=["leaver", "leaver-2", "stayer-a"], is_active=True)
    database.keys.add(token="current", user_id="sa-1", blocked=False)

    await _release(database, "leaver", "leaver-2")

    ((recipients, _, body),) = emails.sent
    assert recipients == ("stayer-a@example.com",)
    assert "deleted users: leaver@example.com, leaver-2@example.com" in body


@pytest.mark.asyncio
async def test_a_database_failure_is_logged_and_does_not_stop_the_deletion(
    database: FakePrismaClient, emails: SentEmails, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def unreachable(where: Mapping[str, object] | None = None) -> Sequence[object]:
        raise ConnectionError("database unreachable")

    monkeypatch.setattr(database.accounts, "find_many", unreachable)

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        await _release(database, "leaver")

    assert "Could not release the service accounts of deleted users ['leaver']" in caplog.text
    assert emails.sent == []


def test_the_rotation_email_escapes_every_value() -> None:
    body: Final = key_rotation_email(
        "<sa>",
        (ShortenedKey("<name>", None, datetime(2027, 1, 1, tzinfo=timezone.utc)),),
        ("<b>leaver</b>",),
    )

    assert "<sa>" not in body
    assert "&lt;sa&gt;" in body
    assert "&lt;name&gt;" in body
    assert "&lt;b&gt;leaver&lt;/b&gt;" in body
    assert "<td>2027-01-01T00:00:00+00:00</td>" in body


@dataclass
class FakeAws:
    """Google's ID token endpoint, AWS STS and SES, as the email path calls them."""

    calls: list[tuple[str, Mapping[str, object]]] = field(default_factory=list)  # mutable-ok: records each call
    threads: list[int] = field(default_factory=list)  # mutable-ok: records where the token was minted

    def fetch_id_token(self, request: object, audience: str) -> str:
        self.threads.append(threading.get_ident())
        self.calls.append(("fetch_id_token", {"audience": audience}))
        return "google-id-token"

    def client(self, service: str, region_name: str | None = None) -> "FakeAws":
        self.calls.append((f"client:{service}", {"region_name": region_name}))
        return self

    def session(
        self, aws_access_key_id: str, aws_secret_access_key: str, aws_session_token: str, region_name: str
    ) -> "FakeAws":
        self.calls.append(
            ("session", {"key": aws_access_key_id, "secret": aws_secret_access_key, "token": aws_session_token})
        )
        return self

    def assume_role_with_web_identity(
        self, RoleArn: str, RoleSessionName: str, WebIdentityToken: str
    ) -> Mapping[str, Mapping[str, str]]:
        self.calls.append(("assume_role_with_web_identity", {"role": RoleArn, "token": WebIdentityToken}))
        return {"Credentials": {"AccessKeyId": "AK", "SecretAccessKey": "SK", "SessionToken": "ST"}}

    def send_raw_email(
        self, Source: str, Destinations: Sequence[str], RawMessage: Mapping[str, str]
    ) -> Mapping[str, object]:
        self.calls.append(("send_raw_email", {"source": Source, "to": Destinations, "data": RawMessage["Data"]}))
        return {"MessageId": "m-1"}


@pytest.fixture
def aws(monkeypatch: pytest.MonkeyPatch) -> FakeAws:
    fake: Final = FakeAws()
    monkeypatch.setattr(id_token, "fetch_id_token", fake.fetch_id_token)
    monkeypatch.setattr(boto3, "client", fake.client)
    monkeypatch.setattr(boto3, "Session", fake.session)
    monkeypatch.setenv("AWS_ROLE_ARN", "arn:aws:iam::123:role/ses-sender")
    monkeypatch.setenv("SENDER_EMAIL", "noreply@example.com")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    return fake


@pytest.mark.asyncio
async def test_the_email_goes_through_ses_with_credentials_from_a_workload_identity_token(aws: FakeAws) -> None:
    await send_email_via_ses(("a@example.com", "b@example.com"), "Subject line", "<p>rotate</p>")

    names: Final = [name for name, _ in aws.calls]
    assert names == [
        "fetch_id_token",
        "client:sts",
        "assume_role_with_web_identity",
        "session",
        "client:ses",
        "send_raw_email",
    ]
    assert aws.calls[0][1] == {"audience": "sts.amazonaws.com"}
    assert aws.calls[2][1] == {"role": "arn:aws:iam::123:role/ses-sender", "token": "google-id-token"}
    assert aws.calls[3][1] == {"key": "AK", "secret": "SK", "token": "ST"}
    assert aws.calls[4][1] == {"region_name": "eu-west-1"}
    sent: Final = aws.calls[5][1]
    assert (sent["source"], sent["to"]) == ("noreply@example.com", ["a@example.com", "b@example.com"])
    email: Final = message_from_string(str(sent["data"]))
    assert (email["Subject"], email["From"], email["To"]) == (
        "Subject line",
        "noreply@example.com",
        "a@example.com, b@example.com",
    )
    assert "<p>rotate</p>" in str(email.get_payload(0))
    assert aws.threads != [threading.get_ident()]


@pytest.mark.parametrize("missing", ["AWS_ROLE_ARN", "SENDER_EMAIL"])
@pytest.mark.asyncio
async def test_the_email_is_skipped_without_its_configuration(
    aws: FakeAws, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.delenv(missing)

    await send_email_via_ses(("a@example.com",), "Subject", "<p>x</p>")

    assert aws.calls == []


@pytest.mark.asyncio
async def test_a_failed_send_is_logged_not_raised(
    aws: FakeAws, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refused(service: str, region_name: str | None = None) -> FakeAws:
        raise PermissionError("sts refused")

    monkeypatch.setattr(boto3, "client", refused)

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        await send_email_via_ses(("a@example.com",), "Subject", "<p>x</p>")

    assert "Failed to send the service-account key-rotation email via AWS SES" in caplog.text


@pytest.mark.parametrize(
    "stored_expiry",
    [
        datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=30),
        (datetime.now(timezone.utc) + timedelta(days=30)).isoformat(),
    ],
    ids=["naive", "iso-string"],
)
@pytest.mark.asyncio
async def test_a_key_expiry_stored_without_a_timezone_or_as_text_is_read_as_utc(
    database: FakePrismaClient, emails: SentEmails, stored_expiry: datetime | str
) -> None:
    database.accounts.add(user_id="sa-1", owner_ids=["leaver", "stayer-a"], is_active=True)
    database.keys.add(token="current", user_id="sa-1", blocked=False, expires=stored_expiry)

    await _release(database, "leaver")

    expiry: Final = _expiry(database, "current")
    assert isinstance(expiry, datetime)
    assert expiry - datetime.now(timezone.utc) < timedelta(days=7, minutes=1)
    assert len(emails.sent) == 1
