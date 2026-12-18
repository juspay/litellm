"""Request and response bodies of the /service-account/* endpoints."""

from datetime import datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

MINIMUM_SERVICE_ACCOUNT_OWNERS: Final = 2


class ServiceAccountKeyInfo(BaseModel):
    """One key a service account holds, as the approver UI shows it."""

    model_config = ConfigDict(frozen=True)

    token: str = Field(description="The hashed key id")
    key_alias: str | None = None
    key_name: str | None = None
    expires: datetime | None = None
    blocked: bool | None = None
    spend: float | None = None
    created_at: datetime | None = None


class ServiceAccountListItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    owner_ids: tuple[str, ...] = ()
    name: str | None = None
    requested_models: tuple[str, ...] = ()
    use_case: str | None = None
    requested_rpm_limit: int | None = None
    requested_parallel_requests_limit: int | None = None
    is_active: bool = False
    is_key_rotation_requested: bool = False
    public_key: str | None = Field(
        default=None, description="The requester's ASCII-armored OpenPGP public key the issued key is encrypted to"
    )
    requester: str | None = Field(default=None, description="The user_id who filed the creation request")
    created_at: datetime | None = None
    keys: tuple[ServiceAccountKeyInfo, ...] = ()


class ServiceAccountListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    service_accounts: tuple[ServiceAccountListItem, ...]


class RequestRotationRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    requested_by_user_id: str = Field(description="The owner filing the request; it must be one of the owner_ids")


class ApproveServiceAccountRequest(BaseModel):
    """Approves a creation or a rotation request, whichever the account is waiting on.

    The fields after `team_id` apply only to a creation request: each one given replaces what the requester
    asked for before the key is issued.
    """

    model_config = ConfigDict(frozen=True)

    user_id: str
    duration: str = Field(description='How long the key stays valid, such as "30d" or "1y"; "-1" never expires')
    team_id: str | None = Field(default=None, description="The team of the issued key; required to approve a creation")
    name: str | None = None
    use_case: str | None = None
    requested_models: tuple[str, ...] | None = None
    requested_rpm_limit: int | None = None
    requested_parallel_requests_limit: int | None = None
    owner_ids: tuple[str, ...] | None = None


class RejectServiceAccountRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    reason: str | None = None


class ApproveServiceAccountResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    key: str = Field(
        description="The issued key, OpenPGP-encrypted to the requester's public key; empty for a rotation, which "
        "keeps the key the owners already hold"
    )
    key_id: str | None = Field(default=None, description="The hashed key id")
    expires: datetime | None = None


class ServiceAccountRequestOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    success: bool
    user_id: str
