"""
Service-account key management.

A service account is a LiteLLM user with a LiteLLM_ServiceAccountTable row. It is
requested through /user/new with ``is_service_account`` (which files a pending
creation request), approved or rejected here, and later renewed through a rotation
request its owners file.

    GET  /service-account/list               accounts in one state (my_keys, creation_requests, rotation_requests)
    POST /service-account/request-rotation   an owner asks for the key to be renewed
    POST /service-account/approve            issue the first key, or extend the current one on rotation
    POST /service-account/reject             drop a creation request, or clear a rotation request

These routes are admin-only (the grid proxy calls them with an admin key). Approving a
creation request encrypts the issued key to the requester's OpenPGP public key, so the
plaintext key never leaves the proxy: only the ciphertext is returned and sent to the
requester and owners by Slack DM. Every lifecycle event DMs the requester and owners
when a Slack bot token is configured, and otherwise posts to the opt-in
``service_account_request`` alert channel.
"""

import asyncio
import re
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Annotated, Final

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi import status as http_status
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.integrations.SlackAlerting.slack_direct_message import SlackDirectMessenger, slack_bot_token
from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.proxy._types import LitellmUserRoles, SpecialModelNames, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import delete_cache_key_objects
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_helpers.key_settings_audit import with_settings_updated_at
from litellm.proxy.management_helpers.service_account_keys import activate_service_account_key
from litellm.proxy.management_helpers.utils import management_endpoint_wrapper
from litellm.proxy.utils import handle_exception_on_proxy
from litellm.repositories.service_account_repository import (
    ServiceAccount,
    ServiceAccountRepository,
    ServiceAccountState,
)
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import VerificationTokenRepository
from litellm.types.integrations.slack_alerting import AlertType
from litellm.types.proxy.management_endpoints.user_requests import NewUserRequest
from litellm.types.proxy.service_accounts import (
    MINIMUM_SERVICE_ACCOUNT_OWNERS,
    ApproveServiceAccountRequest,
    ApproveServiceAccountResponse,
    RejectServiceAccountRequest,
    RequestRotationRequest,
    ServiceAccountKeyInfo,
    ServiceAccountListItem,
    ServiceAccountListResponse,
    ServiceAccountRequestOutcome,
)

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()

SERVICE_ACCOUNT_EMAIL_DOMAIN: Final = "juspay.in"
DEFAULT_SERVICE_ACCOUNT_RPM_LIMIT: Final = 150
DEFAULT_SERVICE_ACCOUNT_PARALLEL_REQUESTS_LIMIT: Final = 10
SERVICE_ACCOUNT_NOTICE_TASK: Final = "service-account-notice"
_PENDING_NOTICES: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: strong refs keep notice tasks alive
_SERVICE_ACCOUNT_ALLOWED_ROUTES: Final = ("llm_api_routes",)
_YEARS: Final = re.compile(r"(\d+)y")
_DAYS_PER_YEAR: Final = 365
_PGP_PUBLIC_KEY_HEADER: Final = "-----BEGIN PGP PUBLIC KEY BLOCK-----"
_PGP_PUBLIC_KEY_FOOTER: Final = "-----END PGP PUBLIC KEY BLOCK-----"
_ENCRYPTED_KEY_FILENAME: Final = "filename.gpg"
_ISSUED_EXPIRY: Final[TypeAdapter[datetime | None]] = TypeAdapter(datetime | None)
_LISTED: Final = TypeAdapter(tuple[object, ...])


class _IssuedKey(BaseModel):
    """The parts of generate_key_helper_fn's key_data the approval reads: the plaintext key, its hash, its expiry."""

    model_config = ConfigDict(frozen=True)

    token: str
    token_id: str
    expires: datetime | None = None


def service_account_slug(name: str | None, fallback: str) -> str:
    """`name` lowercased with every run of characters outside [a-z0-9-] collapsed to one '-', or `fallback` (the
    account's user_id) when nothing is left. Keep in step with the grid-ai-onboarding backend's copy."""
    slug: Final = re.sub(r"-+", "-", re.sub(r"[^a-z0-9-]+", "-", (name or "").strip().lower())).strip("-")
    return slug or fallback


def service_account_key_alias(name: str | None, fallback: str) -> str:
    return f"{service_account_slug(name, fallback)}-service-account"


def service_account_email(name: str | None, fallback: str) -> str:
    return f"{service_account_key_alias(name, fallback)}@{SERVICE_ACCOUNT_EMAIL_DOMAIN}"


def key_duration(duration: str) -> str | None:
    """The key duration to issue: None never expires ("-1" or empty), and "<N>y" is N fixed 365-day years, which
    the shared duration parser does not read because budget windows treat a year as calendar-aware."""
    if not duration or duration == "-1":
        return None
    years: Final = _YEARS.fullmatch(duration)
    return f"{int(years.group(1)) * _DAYS_PER_YEAR}d" if years else duration


def _expires_after(duration: str) -> datetime | None:
    issued: Final = key_duration(duration)
    if issued is None:
        return None
    try:
        return datetime.now(timezone.utc) + timedelta(seconds=duration_in_seconds(issued))
    except ValueError as error:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST, detail=f"Invalid duration {duration!r}: {error}"
        ) from error


def validate_openpgp_public_key(key: str | None) -> str:
    """The stripped key, when it is shaped like an ASCII-armored OpenPGP public key block. This is only the armor
    check; the key is parsed when the issued key is encrypted to it."""
    if not key:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=(
                "A GPG public key is required to request a service account. Paste your ASCII-armored OpenPGP "
                f"public key (it must begin with '{_PGP_PUBLIC_KEY_HEADER}')."
            ),
        )
    stripped: Final = key.strip()
    if not stripped.startswith(_PGP_PUBLIC_KEY_HEADER) or _PGP_PUBLIC_KEY_FOOTER not in stripped:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=(
                "The GPG public key must be an ASCII-armored OpenPGP public key block beginning with "
                f"'{_PGP_PUBLIC_KEY_HEADER}' and ending with '{_PGP_PUBLIC_KEY_FOOTER}'."
            ),
        )
    return stripped


def encrypt_to_public_key(plaintext: str, public_key: str) -> str:
    """`plaintext` as an ASCII-armored OpenPGP message only the holder of `public_key`'s private key can read."""
    try:
        import pgpy  # pyright: ignore[reportMissingTypeStubs]  # pgpy ships no type information
    except ImportError as error:
        raise HTTPException(
            status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"Cannot encrypt the service account key: the proxy is missing the Python module "
                f"'{error.name or 'pgpy'}' (install pgpy, and standard-imghdr on Python 3.13 and later)."
            ),
        ) from error
    try:
        recipient, _ = pgpy.PGPKey.from_blob(public_key)  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType,reportGeneralTypeIssues]  # pgpy is untyped and its from_blob returns (key, subkeys)
        return str(recipient.encrypt(pgpy.PGPMessage.new(plaintext)))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]  # pgpy ships no type information
    except Exception as error:  # noqa: BLE001  # pgpy raises many unrelated types for a key it cannot use
        raise HTTPException(
            status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Failed to encrypt the service account key with the stored GPG public key. The requester must "
                "re-export a valid public key."
            ),
        ) from error


def service_account_request(data: NewUserRequest, caller: UserAPIKeyAuth) -> ServiceAccount | None:
    """The service account a /user/new request asks for, or None when it asks for none. Checked before the user
    is created, so a request that cannot be filed leaves no user behind."""
    if not data.is_service_account:
        return None
    owner_ids: Final = data.owner_ids or ()
    if len(owner_ids) < MINIMUM_SERVICE_ACCOUNT_OWNERS:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=f"is_service_account requires owner_ids with at least {MINIMUM_SERVICE_ACCOUNT_OWNERS} user IDs",
        )
    return ServiceAccount(
        user_id=data.user_id or "",
        owner_ids=owner_ids,
        name=data.name,
        requested_models=data.requested_models or (),
        use_case=data.use_case,
        requested_rpm_limit=(
            DEFAULT_SERVICE_ACCOUNT_RPM_LIMIT if data.requested_rpm_limit is None else data.requested_rpm_limit
        ),
        requested_parallel_requests_limit=(
            DEFAULT_SERVICE_ACCOUNT_PARALLEL_REQUESTS_LIMIT
            if data.requested_parallel_requests_limit is None
            else data.requested_parallel_requests_limit
        ),
        public_key=validate_openpgp_public_key(data.public_key),
        requester=(
            data.requester if caller.user_role == LitellmUserRoles.PROXY_ADMIN and data.requester else caller.user_id
        ),
    )


async def file_service_account_request(
    prisma_client: "PrismaClient", requested: ServiceAccount | None, user_id: str | None
) -> None:
    """Record the creation request /user/new carried for the user it just created, `user_id`, then tell the
    requester and the owners. Nothing to do when it carried none."""
    if requested is None or user_id is None:
        return
    account: Final = requested.model_copy(update={"user_id": user_id})
    await ServiceAccountRepository(prisma_client).file_creation_request(account)
    task: Final = asyncio.create_task(
        notify_service_account_event(prisma_client, account, "creation requested", account.requester),
        name=SERVICE_ACCOUNT_NOTICE_TASK,
    )
    _PENDING_NOTICES.add(task)
    task.add_done_callback(_PENDING_NOTICES.discard)


def _database() -> "PrismaClient":
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Database not connected")
    return prisma_client


async def _account_or_404(prisma_client: "PrismaClient", user_id: str) -> ServiceAccount:
    account: Final = await ServiceAccountRepository(prisma_client).get(user_id)
    if account is None:
        raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail=f"Service account not found: {user_id}")
    return account


def _pending_state(account: ServiceAccount) -> ServiceAccountState:
    state: Final = account.state
    if state is ServiceAccountState.creation_requests or state is ServiceAccountState.rotation_requests:
        return state
    raise HTTPException(
        status_code=http_status.HTTP_409_CONFLICT,
        detail=(
            "Service account is not waiting on a request. A creation request is inactive, and a rotation request "
            "is active with is_key_rotation_requested set."
        ),
    )


async def _emails(prisma_client: "PrismaClient", user_ids: Sequence[str]) -> tuple[str, ...]:
    if not user_ids:
        return ()
    rows: Final = await UserRepository(prisma_client).table.find_many(where={"user_id": {"in": list(user_ids)}})
    by_id: Final = {row.user_id: row.user_email for row in rows}
    return tuple(email for user_id in user_ids if (email := by_id.get(user_id)))


def _slack_value(value: object) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (list, tuple)):
        return ", ".join(_slack_value(item) for item in _LISTED.validate_python(value) if item is not None) or "None"
    return re.sub(r"\s+", " ", str(value)).strip() or "None"


_STATUS_LABELS: Final = {
    ServiceAccountState.creation_requests: "Creation pending",
    ServiceAccountState.my_keys: "Active",
    ServiceAccountState.rotation_requests: "Rotation requested",
}


def _details(account: ServiceAccount, requester_email: str | None, owner_emails: Sequence[str]) -> str:
    state: Final = account.state
    lines: Final = (
        "Service account details:",
        f"Name: {_slack_value(account.name)}",
        f"User ID: {_slack_value(account.user_id)}",
        f"Service account email: {service_account_email(account.name, account.user_id)}",
        f"Key alias: {service_account_key_alias(account.name, account.user_id)}",
        f"Requester: {_slack_value(requester_email or account.requester)}",
        f"Owners: {_slack_value(tuple(owner_emails) or account.owner_ids)}",
        f"Use case: {_slack_value(account.use_case)}",
        f"Requested models: {_slack_value(account.requested_models)}",
        f"Requested RPM limit: {_slack_value(account.requested_rpm_limit)}",
        f"Requested parallel requests limit: {_slack_value(account.requested_parallel_requests_limit)}",
        f"Status: {'Inactive' if state is None else _STATUS_LABELS[state]}",
        f"Active: {_slack_value(account.is_active)}",
        f"Key rotation requested: {_slack_value(account.is_key_rotation_requested)}",
        f"GPG public key on file: {_slack_value(bool(account.public_key))}",
        *((f"Created at: {account.created_at}",) if account.created_at else ()),
    )
    return "\n".join(lines)


async def _recipients(
    prisma_client: "PrismaClient", account: ServiceAccount, requester_id: str | None
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    """The requester's email, the owners' emails, and everyone to message, the requester first and nobody twice."""
    requester_emails: Final = await _emails(prisma_client, (requester_id,) if requester_id else ())
    owner_emails: Final = await _emails(prisma_client, account.owner_ids)
    requester_email: Final = requester_emails[0] if requester_emails else None
    return requester_email, owner_emails, tuple(dict.fromkeys((*requester_emails, *owner_emails)))


async def _post_to_alert_channel(message: str) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    await proxy_logging_obj.slack_alerting_instance.send_alert(
        message=message, level="Low", alert_type=AlertType.service_account_request, alerting_metadata={}
    )


def _messenger() -> SlackDirectMessenger | None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    token: Final = slack_bot_token()
    if token is None:
        return None
    return SlackDirectMessenger(http=proxy_logging_obj.slack_alerting_instance.async_http_handler, token=token)


async def _direct_message(recipients: Sequence[str], message: str) -> None:
    """DM every recipient; when there is no bot token, nobody to message, or no DM got through, post to the
    service_account_request alert channel instead."""
    messenger: Final = _messenger()
    delivered: Final = (
        [await messenger.send_text(email, message) for email in recipients] if messenger is not None else []
    )
    if any(delivered):
        return
    if messenger is not None and recipients:
        verbose_proxy_logger.warning("No service-account Slack DM was delivered; posting to the alert channel")
    await _post_to_alert_channel(message)


async def notify_service_account_event(
    prisma_client: "PrismaClient", account: ServiceAccount, event: str, requester_id: str | None, extra: str = ""
) -> None:
    """Tell the requester and the owners about a lifecycle event. Never raises: a Slack problem must not undo or
    fail the change it reports."""
    try:
        requester_email, owner_emails, recipients = await _recipients(prisma_client, account, requester_id)
        body: Final = f"`Service Account {event}`\n{_details(account, requester_email, owner_emails)}"
        await _direct_message(recipients, f"{body}\n{extra}" if extra else body)
    except Exception as error:  # noqa: BLE001  # a notification failure must not fail the request that sent it
        verbose_proxy_logger.warning("Service account %s notification failed: %s", event, error)


async def _deliver_encrypted_key(
    prisma_client: "PrismaClient",
    account: ServiceAccount,
    encrypted_key: str,
    expires: datetime | None,
    extra: str,
) -> None:
    """Send the creation approval with the encrypted key attached as filename.gpg, or, when no file upload gets
    through, with the ciphertext inline. The plaintext key is never sent."""
    try:
        requester_email, owner_emails, recipients = await _recipients(prisma_client, account, account.requester)
        message: Final = (
            "`Service Account creation approved`\n"
            f"{_details(account, requester_email, owner_emails)}\n{extra}\n"
            f"{f'Key expires: {expires}' if expires else 'Key never expires.'}\n"
            f"Your service account key is attached as `{_ENCRYPTED_KEY_FILENAME}`, encrypted to the GPG public key "
            "submitted with the request. Download it and decrypt locally with:\n"
            f"    gpg --decrypt {_ENCRYPTED_KEY_FILENAME}\n"
            "Keep the matching private key safe; only that key can read this file."
        )
        messenger: Final = _messenger()
        sent: Final = (
            [
                await messenger.send_file(email, message, _ENCRYPTED_KEY_FILENAME, encrypted_key.encode())
                for email in recipients
            ]
            if messenger is not None
            else []
        )
        if any(sent):
            return
        await _direct_message(
            recipients,
            f"{message}\n\nThe Slack file upload failed, so the encrypted key is included below. Save it as "
            f"`{_ENCRYPTED_KEY_FILENAME}`, then run:\n    gpg --decrypt {_ENCRYPTED_KEY_FILENAME}\n\n"
            f"```\n{encrypted_key}\n```",
        )
    except Exception as error:  # noqa: BLE001  # a notification failure must not fail the approval that sent it
        verbose_proxy_logger.warning("Service account encrypted key delivery failed: %s", error)


async def _list_item(prisma_client: "PrismaClient", account: ServiceAccount) -> ServiceAccountListItem:
    keys: Final = await VerificationTokenRepository(prisma_client).find_by_user_id(account.user_id)
    return ServiceAccountListItem.model_validate(
        {
            **account.model_dump(),
            "keys": tuple(
                ServiceAccountKeyInfo(
                    token=key.token or "",
                    key_alias=key.key_alias,
                    key_name=key.key_name,
                    expires=_ISSUED_EXPIRY.validate_python(key.expires),
                    blocked=key.blocked,
                    spend=key.spend,
                    created_at=key.created_at,
                )
                for key in keys
            ),
        }
    )


_SERVICE_ACCOUNT_READERS: Final = frozenset((LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY))


@router.get(
    "/service-account/list",
    tags=["service account management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=ServiceAccountListResponse,
)
@management_endpoint_wrapper
async def list_service_accounts(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    status: ServiceAccountState = ServiceAccountState.my_keys,
    owner_user_id: str | None = None,
) -> ServiceAccountListResponse:
    """Service accounts in one state: `my_keys` (active), `creation_requests` or `rotation_requests`.
    `owner_user_id` keeps only accounts that user owns. Proxy admins and admin viewers read every state for any
    owner; any other caller reads only the active accounts they own themselves, whatever `owner_user_id` says."""
    try:
        can_read_all: Final = user_api_key_dict.user_role in _SERVICE_ACCOUNT_READERS
        if status != ServiceAccountState.my_keys and not can_read_all:
            raise HTTPException(
                status_code=http_status.HTTP_403_FORBIDDEN,
                detail="Only proxy admins can list service account request queues",
            )
        owner: Final = owner_user_id if can_read_all else user_api_key_dict.user_id
        if owner is None and not can_read_all:
            return ServiceAccountListResponse(service_accounts=())
        prisma_client: Final = _database()
        accounts: Final = await ServiceAccountRepository(prisma_client).list_in_state(status, owner)
        return ServiceAccountListResponse(
            service_accounts=tuple([await _list_item(prisma_client, account) for account in accounts])
        )
    except HTTPException:
        raise
    except Exception as error:  # noqa: BLE001  # every other failure becomes the proxy's error response
        raise handle_exception_on_proxy(error)


@router.post(
    "/service-account/request-rotation",
    tags=["service account management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=ServiceAccountRequestOutcome,
)
@management_endpoint_wrapper
async def request_service_account_rotation(
    data: RequestRotationRequest,
    background_tasks: BackgroundTasks,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ServiceAccountRequestOutcome:
    """An owner asks for the key of an active service account to be renewed.

    The requester is the authenticated caller, never the request body: a full proxy admin (the grid proxy's
    delegation path) may file on behalf of the named requested_by_user_id, who must still be an owner, and any
    other caller must be an owner themselves (fork #308)."""
    try:
        prisma_client: Final = _database()
        account: Final = await _account_or_404(prisma_client, data.user_id)
        requester_id: Final = (
            data.requested_by_user_id
            if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
            else user_api_key_dict.user_id
        )
        if requester_id not in account.owner_ids:
            raise HTTPException(
                status_code=http_status.HTTP_403_FORBIDDEN,
                detail="Only service account owners can request a key rotation",
            )
        if account.state is not ServiceAccountState.my_keys:
            raise HTTPException(
                status_code=http_status.HTTP_409_CONFLICT,
                detail=(
                    "A key rotation is already requested for this service account"
                    if account.is_key_rotation_requested
                    else "Service account is not active; request a creation instead"
                ),
            )
        await ServiceAccountRepository(prisma_client).move_to(
            data.user_id, ServiceAccountState.rotation_requests, requester=requester_id
        )
        background_tasks.add_task(
            notify_service_account_event,
            prisma_client,
            account.model_copy(update={"is_key_rotation_requested": True}),
            "rotation requested",
            requester_id,
        )
        return ServiceAccountRequestOutcome(success=True, user_id=data.user_id)
    except HTTPException:
        raise
    except Exception as error:  # noqa: BLE001  # every other failure becomes the proxy's error response
        raise handle_exception_on_proxy(error)


async def _approve_rotation(
    prisma_client: "PrismaClient",
    account: ServiceAccount,
    data: ApproveServiceAccountRequest,
    background_tasks: BackgroundTasks,
) -> ApproveServiceAccountResponse:
    """A rotation keeps the secret the owners already hold and gives it a fresh validity window: the usable key's
    expiry moves to now plus `duration`, and no key is minted or blocked."""
    keys: Final = await VerificationTokenRepository(prisma_client).find_by_user_id(account.user_id)
    current: Final = next((key for key in keys if not key.blocked), keys[0] if keys else None)
    if current is None or not current.token:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=(
                "No existing key found to extend for this service account. Reject the rotation request and "
                "approve a creation instead."
            ),
        )
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    expires: Final = _expires_after(data.duration)
    await VerificationTokenRepository(prisma_client).table.update(
        where={"token": current.token}, data=with_settings_updated_at({"expires": expires})
    )
    await delete_cache_key_objects(
        hashed_tokens=(current.token,), user_api_key_cache=user_api_key_cache, proxy_logging_obj=proxy_logging_obj
    )
    await ServiceAccountRepository(prisma_client).move_to(account.user_id, ServiceAccountState.my_keys)
    background_tasks.add_task(
        notify_service_account_event,
        prisma_client,
        account.model_copy(update={"is_key_rotation_requested": False}),
        "rotation approved",
        account.requester,
        f"Key expiry extended to: {expires}" if expires else "Key expiry cleared (never expires)",
    )
    return ApproveServiceAccountResponse(user_id=account.user_id, key="", key_id=current.token, expires=expires)


def _creation_edits(data: ApproveServiceAccountRequest) -> dict[str, object]:  # mutable-ok: a Prisma update payload
    if data.owner_ids is not None and len(data.owner_ids) < MINIMUM_SERVICE_ACCOUNT_OWNERS:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=f"A service account requires at least {MINIMUM_SERVICE_ACCOUNT_OWNERS} owners.",
        )
    edits: Final = {
        "name": data.name,
        "use_case": data.use_case,
        "requested_models": None if data.requested_models is None else list(data.requested_models),
        "requested_rpm_limit": data.requested_rpm_limit,
        "requested_parallel_requests_limit": data.requested_parallel_requests_limit,
        "owner_ids": None if data.owner_ids is None else list(data.owner_ids),
    }
    return {field: value for field, value in edits.items() if value is not None}


async def _block_issued_key(prisma_client: "PrismaClient", user_id: str, token: str) -> None:
    """Undo a creation approval that minted a key but could not finish: the key is blocked and the request stays
    pending, so it can be approved again once the problem is fixed."""
    try:
        await VerificationTokenRepository(prisma_client).table.update(where={"token": token}, data={"blocked": True})
        await ServiceAccountRepository(prisma_client).move_to(user_id, ServiceAccountState.creation_requests)
    except Exception as error:  # noqa: BLE001  # best effort; the original failure is what the caller reports
        verbose_proxy_logger.warning("Could not block the key issued to %s after a failed approval: %s", user_id, error)


async def _approve_creation(
    prisma_client: "PrismaClient",
    account: ServiceAccount,
    data: ApproveServiceAccountRequest,
    caller: UserAPIKeyAuth,
    background_tasks: BackgroundTasks,
) -> ApproveServiceAccountResponse:
    """Issue the first key, scoped to `team_id`'s models, LLM routes only, with the requested limits, and return
    it encrypted to the requester's public key."""
    from litellm.proxy.management_endpoints.internal_user_endpoints import (
        _add_user_to_team,  # pyright: ignore[reportPrivateUsage]  # the team-join path /user/new uses
    )
    from litellm.proxy.management_endpoints.key_management_endpoints import (
        generate_key_helper_fn,  # pyright: ignore[reportUnknownVariableType]  # legacy untyped helper; result validated by _IssuedKey
    )
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    if not data.team_id:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail="team_id is required to approve (pick a team for the key).",
        )
    if not account.public_key:
        raise HTTPException(
            status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Service account has no GPG public key on file, so the issued key cannot be encrypted. Reject this "
                "request and have the requester file it again with a valid public key."
            ),
        )
    _expires_after(data.duration)
    edits: Final = _creation_edits(data)
    approved: Final = account.model_copy(update={**edits, "is_active": True, "is_key_rotation_requested": False})
    if edits:
        await ServiceAccountRepository(prisma_client).update_request(account.user_id, edits)
    changed_by: Final = caller.user_id or account.requester or account.user_id
    issued: Final = _IssuedKey.model_validate(
        await generate_key_helper_fn(  # pyright: ignore[reportUnknownArgumentType]  # returns an untyped key_data dict
            request_type="key",
            user_id=account.user_id,
            key_alias=service_account_key_alias(approved.name, account.user_id),
            team_id=data.team_id,
            duration=key_duration(data.duration),
            models=[SpecialModelNames.all_team_models.value],
            max_parallel_requests=approved.requested_parallel_requests_limit,
            rpm_limit=approved.requested_rpm_limit,
            created_by=changed_by,
            updated_by=changed_by,
            allowed_routes=list(_SERVICE_ACCOUNT_ALLOWED_ROUTES),
            table_name="key",
        )
    )
    token: Final = issued.token_id
    expires: Final = issued.expires
    try:
        encrypted_key: Final = encrypt_to_public_key(issued.token, account.public_key)
        await activate_service_account_key(
            user_id=account.user_id,
            new_key_token=token,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        email: Final = service_account_email(approved.name, account.user_id)
        await _add_user_to_team(
            user_id=account.user_id, team_id=data.team_id, user_api_key_dict=caller, user_email=email
        )
        await UserRepository(prisma_client).table.update(
            where={"user_id": account.user_id},
            data={
                "team_id": data.team_id,
                "teams": {"set": [data.team_id]},
                "models": [SpecialModelNames.no_default_models.value],
                **({"user_email": email} if data.name is not None else {}),
            },
        )
    except Exception:
        await _block_issued_key(prisma_client, account.user_id, token)
        raise
    background_tasks.add_task(
        _deliver_encrypted_key,
        prisma_client,
        approved,
        encrypted_key,
        expires,
        f"Team: {data.team_id}\nKey ID: {token}",
    )
    return ApproveServiceAccountResponse(user_id=account.user_id, key=encrypted_key, key_id=token, expires=expires)


def _refuse_self_approval(account: ServiceAccount, approver: UserAPIKeyAuth) -> None:
    if account.requester is None and approver.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail=(
                "Separation of duties: this request has no recorded requester, so only the master key can approve "
                "it. Otherwise reject it and have the requester re-file."
            ),
        )
    if account.requester is not None and account.requester == approver.user_id:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="Separation of duties: the requester of a service account request cannot approve it",
        )


@router.post(
    "/service-account/approve",
    tags=["service account management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=ApproveServiceAccountResponse,
)
@management_endpoint_wrapper
async def approve_service_account(
    data: ApproveServiceAccountRequest,
    background_tasks: BackgroundTasks,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ApproveServiceAccountResponse:
    """Approve whichever request the account is waiting on. A creation issues its first key, and the request's
    fields given here replace what the requester asked for. A rotation extends the current key's expiry.

    Approving mints or extends key material, so the handler itself requires a full proxy admin rather than relying
    on route allowlists or the grid proxy to keep anyone else out (fork #308)."""
    try:
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
            raise HTTPException(
                status_code=http_status.HTTP_403_FORBIDDEN,
                detail="Only proxy admins can approve service account requests",
            )
        prisma_client: Final = _database()
        account: Final = await _account_or_404(prisma_client, data.user_id)
        _refuse_self_approval(account, user_api_key_dict)
        if _pending_state(account) is ServiceAccountState.rotation_requests:
            return await _approve_rotation(prisma_client, account, data, background_tasks)
        return await _approve_creation(prisma_client, account, data, user_api_key_dict, background_tasks)
    except HTTPException:
        raise
    except Exception as error:  # noqa: BLE001  # every other failure becomes the proxy's error response
        raise handle_exception_on_proxy(error)


@router.post(
    "/service-account/reject",
    tags=["service account management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=ServiceAccountRequestOutcome,
)
@management_endpoint_wrapper
async def reject_service_account(
    data: RejectServiceAccountRequest,
    background_tasks: BackgroundTasks,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ServiceAccountRequestOutcome:
    """Reject whichever request the account is waiting on. A rejected creation deletes the account and its user,
    which has no key yet; a rejected rotation keeps the account and its key as they are.

    Rejecting can delete a user row, so the handler itself requires a full proxy admin (fork #308)."""
    try:
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
            raise HTTPException(
                status_code=http_status.HTTP_403_FORBIDDEN,
                detail="Only proxy admins can reject service account requests",
            )
        prisma_client: Final = _database()
        account: Final = await _account_or_404(prisma_client, data.user_id)
        accounts: Final = ServiceAccountRepository(prisma_client)
        creation: Final = _pending_state(account) is ServiceAccountState.creation_requests
        if creation:
            await accounts.delete(data.user_id)
            try:
                await UserRepository(prisma_client).table.delete(where={"user_id": data.user_id})
            except Exception as error:  # noqa: BLE001  # the request record is gone, which is what rejecting means
                verbose_proxy_logger.warning("Could not delete user %s on creation reject: %s", data.user_id, error)
        else:
            await accounts.move_to(data.user_id, ServiceAccountState.my_keys)
        background_tasks.add_task(
            notify_service_account_event,
            prisma_client,
            account if creation else account.model_copy(update={"is_key_rotation_requested": False}),
            "creation rejected" if creation else "rotation rejected",
            account.requester,
            f"Reason: {data.reason}" if data.reason else "",
        )
        return ServiceAccountRequestOutcome(success=True, user_id=data.user_id)
    except HTTPException:
        raise
    except Exception as error:  # noqa: BLE001  # every other failure becomes the proxy's error response
        raise handle_exception_on_proxy(error)
