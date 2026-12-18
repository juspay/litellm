"""
What deleting users does to the service accounts they own or are.

A deleted user stops owning every service account it co-owned. When an account still has
owners left, its usable keys are given at most seven more days, and the remaining owners
are emailed (through AWS SES) to rotate them: the removed owner may have held the secret.
An account left with no owners keeps its keys as they are. A deleted user that is itself
a service account loses its LiteLLM_ServiceAccountTable row.

The email goes out with credentials from AWS STS AssumeRoleWithWebIdentity, using an ID
token minted for the pod by GKE Workload Identity, so no cloud credential is mounted. It
needs AWS_ROLE_ARN and SENDER_EMAIL (and optionally AWS_REGION, default ap-south-1), and
is skipped when either is unset.
"""

import asyncio
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape
from itertools import chain
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol

from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.attribute_shapes import require_attributes
from litellm.proxy.auth.auth_checks import delete_cache_key_objects
from litellm.proxy.management_helpers.key_settings_audit import with_settings_updated_at
from litellm.repositories.service_account_repository import ServiceAccount, ServiceAccountRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import VerificationTokenRepository

if TYPE_CHECKING:
    from litellm.proxy.auth.auth_checks import UserApiKeyCache
    from litellm.proxy.utils import PrismaClient, ProxyLogging

AWS_STS_AUDIENCE: Final = "sts.amazonaws.com"
KEY_GRACE_AFTER_OWNER_REMOVAL: Final = timedelta(days=7)
KEY_ROTATION_EMAIL_SUBJECT: Final = "Action Required: Service Account Key Rotation Needed"
KEY_ROTATION_EMAIL_TASK: Final = "service-account-key-rotation-email"
_PENDING_EMAILS: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: strong refs keep email tasks alive


_TOKEN: Final = TypeAdapter(str)


class _SesClient(Protocol):
    def send_raw_email(
        self, *, Source: str, Destinations: Sequence[str], RawMessage: Mapping[str, str]
    ) -> Mapping[str, object]: ...


class ShortenedKey(NamedTuple):
    key_name: str | None
    key_alias: str | None
    expires: datetime


def key_rotation_email(account: str, keys: Sequence[ShortenedKey], deleted_users: Sequence[str]) -> str:
    """The HTML body asking the remaining owners of `account` to rotate `keys`. Every value is escaped."""
    rows: Final = "".join(
        f"<tr><td>{escape(key.key_name or '-')}</td><td>{escape(key.key_alias or '-')}</td>"
        f"<td>{escape(key.expires.isoformat())}</td></tr>"
        for key in keys
    )
    return (
        "<h2>Service Account Owner Removed: Action Required</h2>"
        f"<p>A co-owner of your service account has been removed (deleted users: "
        f"{escape(', '.join(deleted_users))}).</p>"
        f"<p>The following keys for service account <strong>{escape(account)}</strong> have had their expiry "
        "shortened to <strong>7 days from now</strong>. Please rotate them before expiry or they will become "
        "unusable.</p><hr>"
        "<table border='1' cellpadding='8'><tr><th>Key Name</th><th>Key Alias</th><th>New Expiry (UTC)</th></tr>"
        f"{rows}</table>"
        "<p><em>This is an automated message from the LiteLLM Proxy.</em></p>"
    )


def _send_email_via_ses_blocking(receiver_emails: Sequence[str], subject: str, html_body: str) -> None:
    """Mint a Workload Identity ID token, exchange it at AWS STS, and send through SES. Blocking: run it only
    through `send_email_via_ses`."""
    role_arn: Final = os.getenv("AWS_ROLE_ARN")
    sender: Final = os.getenv("SENDER_EMAIL")
    region: Final = os.getenv("AWS_REGION", "ap-south-1")
    if not role_arn or not sender:
        verbose_proxy_logger.warning("AWS_ROLE_ARN or SENDER_EMAIL not set, skipping key-rotation email")
        return
    try:
        import boto3
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token
    except ImportError as error:
        verbose_proxy_logger.warning("Cannot send the key-rotation email, a dependency is missing: %s", error)
        return
    web_identity_token: Final = _TOKEN.validate_python(
        id_token.fetch_id_token(  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # google-auth is untyped here
            google_requests.Request(), AWS_STS_AUDIENCE
        )
    )
    credentials: Final = boto3.client("sts").assume_role_with_web_identity(
        RoleArn=role_arn, RoleSessionName="litellm-sa-key-rotation", WebIdentityToken=web_identity_token
    )["Credentials"]
    message: Final = MIMEMultipart()
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = ", ".join(receiver_emails)
    message.attach(MIMEText(html_body, "html"))
    session: Final = boto3.Session(
        aws_access_key_id=credentials["AccessKeyId"],
        aws_secret_access_key=credentials["SecretAccessKey"],
        aws_session_token=credentials["SessionToken"],
        region_name=region,
    )
    ses: Final = require_attributes(
        session.client("ses", region_name=region),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # no SES stubs are installed
        _SesClient,
        "send_raw_email",
    )
    ses.send_raw_email(Source=sender, Destinations=list(receiver_emails), RawMessage={"Data": message.as_string()})


async def send_email_via_ses(receiver_emails: Sequence[str], subject: str, html_body: str) -> None:
    """Send an email through SES off the event loop: the token mint, STS and SES calls are all blocking. Never
    raises; a failed send is logged with its traceback."""
    try:
        await asyncio.to_thread(_send_email_via_ses_blocking, receiver_emails, subject, html_body)
    except Exception:  # noqa: BLE001  # an email failure must not fail or undo the deletion that sent it
        verbose_proxy_logger.exception("Failed to send the service-account key-rotation email via AWS SES")


async def _emails_by_user_id(
    prisma_client: "PrismaClient", user_ids: Sequence[str]
) -> dict[str, str]:  # mutable-ok: a lookup built once and only read
    rows: Final = await UserRepository(prisma_client).table.find_many(where={"user_id": {"in": list(user_ids)}})
    return {row.user_id: row.user_email for row in rows if row.user_email}


async def _shorten_usable_keys(
    prisma_client: "PrismaClient",
    account: ServiceAccount,
    now: datetime,
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging | None",
) -> tuple[ShortenedKey, ...]:
    """Give every usable, unexpired key of `account` at most KEY_GRACE_AFTER_OWNER_REMOVAL more life."""
    deadline: Final = now + KEY_GRACE_AFTER_OWNER_REMOVAL
    keys: Final = await VerificationTokenRepository(prisma_client).find_by_user_id(account.user_id)
    usable: Final = tuple(
        (key, None if key.expires is None else _aware(key.expires))
        for key in keys
        if key.token and not key.blocked and (key.expires is None or _aware(key.expires) > now)
    )
    shortened: Final = tuple(
        (
            key.token or "",
            ShortenedKey(key.key_name, key.key_alias, deadline if expires is None else min(expires, deadline)),
        )
        for key, expires in usable
    )
    for token, key in shortened:
        _ = await VerificationTokenRepository(prisma_client).table.update(
            where={"token": token}, data=with_settings_updated_at({"expires": key.expires})
        )
    if shortened:
        await delete_cache_key_objects(
            hashed_tokens=tuple(token for token, _ in shortened),
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    return tuple(key for _, key in shortened)


def _aware(moment: str | datetime) -> datetime:
    parsed: Final = datetime.fromisoformat(moment) if isinstance(moment, str) else moment
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _send_in_background(receiver_emails: Sequence[str], html_body: str) -> None:
    task: Final = asyncio.create_task(
        send_email_via_ses(receiver_emails, KEY_ROTATION_EMAIL_SUBJECT, html_body), name=KEY_ROTATION_EMAIL_TASK
    )
    _PENDING_EMAILS.add(task)
    task.add_done_callback(_PENDING_EMAILS.discard)


async def _release_account(
    prisma_client: "PrismaClient",
    account: ServiceAccount,
    deleted: frozenset[str],
    deleted_names: Sequence[str],
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging | None",
) -> None:
    remaining: Final = tuple(owner for owner in account.owner_ids if owner not in deleted)
    shortened: Final = (
        await _shorten_usable_keys(
            prisma_client, account, datetime.now(timezone.utc), user_api_key_cache, proxy_logging_obj
        )
        if remaining
        else ()
    )
    await ServiceAccountRepository(prisma_client).update_request(
        account.user_id, {"owner_ids": {"set": list(remaining)}}
    )
    owner_emails: Final = tuple((await _emails_by_user_id(prisma_client, remaining)).values())
    if not shortened or not owner_emails:
        return
    account_email: Final = (await _emails_by_user_id(prisma_client, (account.user_id,))).get(account.user_id)
    _send_in_background(owner_emails, key_rotation_email(account_email or account.user_id, shortened, deleted_names))


async def release_service_accounts_of_deleted_users(
    prisma_client: "PrismaClient",
    deleted_user_ids: Sequence[str],
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging | None",
) -> None:
    """Run before the users are deleted, while their emails can still be read. Never raises: removing a user's
    access must not be blocked by service-account bookkeeping, so a failure here is logged and the deletion goes
    ahead."""
    if not deleted_user_ids:
        return
    try:
        await _release_service_accounts(prisma_client, deleted_user_ids, user_api_key_cache, proxy_logging_obj)
    except Exception:  # noqa: BLE001  # the deletion must go ahead; the traceback is logged
        verbose_proxy_logger.exception("Could not release the service accounts of deleted users %s", deleted_user_ids)


async def _release_service_accounts(
    prisma_client: "PrismaClient",
    deleted_user_ids: Sequence[str],
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging | None",
) -> None:
    accounts: Final = ServiceAccountRepository(prisma_client)
    deleted: Final = frozenset(deleted_user_ids)
    deleted_emails: Final = await _emails_by_user_id(prisma_client, deleted_user_ids)
    deleted_names: Final = tuple(deleted_emails.get(user_id, user_id) for user_id in deleted_user_ids)
    co_owned: Final = [await accounts.list_owned_by(user_id) for user_id in deleted_user_ids]
    owned: Final = {account.user_id: account for account in chain.from_iterable(co_owned)}
    for account in (account for account in owned.values() if account.user_id not in deleted):
        await _release_account(prisma_client, account, deleted, deleted_names, user_api_key_cache, proxy_logging_obj)
    _ = await accounts.delete_many(deleted_user_ids)
