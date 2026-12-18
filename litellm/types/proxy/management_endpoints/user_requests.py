from collections.abc import Mapping
from typing import Annotated, Final, Literal

from pydantic import AfterValidator, Field, field_validator, model_validator

from litellm.models.budget import BudgetRolloverCap
from litellm.models.user import LiteLLM_UserTable
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.management_endpoints.request_base import GenerateRequestBase
from litellm.types.utils import LiteLLMPydanticObjectBase


class NewUserRequestTeam(LiteLLMPydanticObjectBase):
    team_id: str
    max_budget_in_team: float | None = None
    user_role: Literal["user", "admin"] = "user"


def _validate_custom_user_id(value: str) -> str:
    normalized: Final = value.strip()
    if not normalized:
        raise ValueError("user_id must not be empty or contain only whitespace")
    if "\x00" in normalized:
        raise ValueError("user_id must not contain NUL characters")
    return normalized


class NewUserRequest(GenerateRequestBase):
    user_id: Annotated[str, AfterValidator(_validate_custom_user_id)] | None = None
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    max_budget: float | None = None
    rollover_max_budget: BudgetRolloverCap | None = None
    user_email: str | None = None
    user_alias: str | None = None
    user_role: (
        Literal[
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER_VIEW_TEAM_ADMIN,
        ]
        | None
    ) = None
    teams: list[str] | list[NewUserRequestTeam] | None = None
    auto_create_key: bool = True  # flag used for returning a key as part of the /user/new response
    send_invite_email: bool | None = None
    sso_user_id: str | None = None
    organizations: list[str] | None = None
    password: str | None = None
    # A service-account creation request. With is_service_account set, the new user is filed as a pending
    # service account (see /service-account/approve); these fields live on LiteLLM_ServiceAccountTable, never on
    # the user or a key.
    is_service_account: bool | None = None
    owner_ids: tuple[str, ...] | None = Field(default=None, description="The service account's owners, at least 2")
    name: str | None = Field(default=None, description="The service account's name, which its key alias derives from")
    requested_models: tuple[str, ...] | None = None
    use_case: str | None = None
    requested_rpm_limit: int | None = Field(default=None, ge=0, description="Defaults to 150")
    requested_parallel_requests_limit: int | None = Field(default=None, ge=0, description="Defaults to 10")
    public_key: str | None = Field(
        default=None, description="The requester's ASCII-armored OpenPGP public key the issued key is encrypted to"
    )
    requester: str | None = Field(default=None, description="The user_id filing the request; defaults to the caller")

    @field_validator("password")
    @classmethod
    def password_not_supported(cls, value: str | None) -> str | None:
        if value is not None:
            raise ValueError(
                "password cannot be set via /user/new. Users set their own password through an "
                "invitation link (POST /invitation/new)."
            )
        return value


SERVICE_ACCOUNT_REQUEST_FIELDS: Final = frozenset(
    {
        "is_service_account",
        "owner_ids",
        "name",
        "requested_models",
        "use_case",
        "requested_rpm_limit",
        "requested_parallel_requests_limit",
        "public_key",
        "requester",
    }
)


class UpdateUserRequestNoUserIDorEmail(GenerateRequestBase):  # shared with BulkUpdateUserRequest
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    # repr=False keeps the plaintext out of management-endpoint alerts, which str() the request model
    password: str | None = Field(default=None, repr=False)
    spend: float | None = None
    metadata: dict[object, object] | None = None
    user_alias: str | None = None
    user_role: (
        Literal[
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER_VIEW_TEAM_ADMIN,
        ]
        | None
    ) = None
    max_budget: float | None = None
    rollover_max_budget: BudgetRolloverCap | None = None


class UpdateUserRequest(UpdateUserRequestNoUserIDorEmail):
    # Note: the defaults of all Params here MUST BE NONE
    # else they will get overwritten
    user_id: str | None = None
    user_email: str | None = None

    @model_validator(mode="before")
    @classmethod
    def check_user_info(cls, values: Mapping[str, object]) -> Mapping[str, object]:
        if values.get("user_id") is None and values.get("user_email") is None:
            raise ValueError("Either user id or user email must be provided")
        return values


class LiteLLM_UserTableWithKeyCount(LiteLLM_UserTable):
    key_count: int = 0
