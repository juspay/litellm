"""Preserve unlicensed team updates by moving premium fields under metadata before the maintained handler."""

import inspect
from collections.abc import Mapping
from typing import Annotated, Final

from fastapi import APIRouter, Depends, Header, Request
from typing_extensions import Protocol

from litellm.proxy._types import (
    LiteLLM_ManagementEndpoint_MetadataFields_Premium,
    UpdateTeamRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.team_endpoints import update_team
from litellm.proxy.management_helpers.utils import management_endpoint_wrapper

router: Final = APIRouter()


class _UpdateTeamHandler(Protocol):
    async def __call__(
        self,
        *,
        data: UpdateTeamRequest,
        http_request: Request,
        user_api_key_dict: UserAPIKeyAuth,
        litellm_changed_by: str | None = None,
    ) -> Mapping[str, object]: ...


def _team_update_without_premium_top_level_fields(data: UpdateTeamRequest) -> UpdateTeamRequest:
    data_json: Final[Mapping[str, object]] = data.model_dump(exclude_unset=True)
    moved_fields: Final[Mapping[str, object]] = {
        field: data_json[field]
        for field in LiteLLM_ManagementEndpoint_MetadataFields_Premium
        if field in data_json and data_json[field] is not None
    }
    if not moved_fields:
        return data
    existing_metadata: Final[Mapping[str, object]] = (
        data_json["metadata"] if isinstance(data_json.get("metadata"), Mapping) else {}
    )
    remaining_fields: Final[Mapping[str, object]] = {
        key: value for key, value in data_json.items() if key not in moved_fields
    }
    return UpdateTeamRequest.model_validate(
        {
            **remaining_fields,
            "metadata": {**existing_metadata, **moved_fields},
        }
    )


@router.post(
    "/team/update",
    tags=["team management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=None,
)
@management_endpoint_wrapper
async def update_team_custom(
    data: UpdateTeamRequest,
    http_request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    litellm_changed_by: Annotated[
        str | None,
        Header(
            description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
        ),
    ] = None,
) -> Mapping[str, object]:
    delegated: Final[_UpdateTeamHandler] = inspect.unwrap(update_team)
    return await delegated(
        data=_team_update_without_premium_top_level_fields(data),
        http_request=http_request,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )
