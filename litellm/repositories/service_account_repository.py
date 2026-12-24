"""
Rows of LiteLLM_ServiceAccountTable.

A service account is a LiteLLM user with a row here. Two flags drive its life:
``is_active`` turns on when its first key is issued, and ``is_key_rotation_requested``
is set by an owner who wants the key renewed. Together they give the three states the
approval flow lists: a creation request (neither flag), an active account (active
only) and a rotation request (both).
"""

from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import Enum
from typing import Final

from pydantic import BaseModel, ConfigDict

from litellm.repositories.table_repositories import PrismaTableRepository


class ServiceAccountState(str, Enum):
    creation_requests = "creation_requests"
    my_keys = "my_keys"
    rotation_requests = "rotation_requests"


class ServiceAccount(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    user_id: str
    owner_ids: tuple[str, ...] = ()
    name: str | None = None
    requested_models: tuple[str, ...] = ()
    use_case: str | None = None
    requested_rpm_limit: int | None = None
    requested_parallel_requests_limit: int | None = None
    is_active: bool = False
    is_key_rotation_requested: bool = False
    public_key: str | None = None
    requester: str | None = None
    created_at: datetime | None = None

    @property
    def state(self) -> ServiceAccountState | None:
        """The pending or active state this row is in; None for an inactive row with a rotation flag, which no
        flow writes."""
        match (self.is_active, self.is_key_rotation_requested):
            case (False, False):
                return ServiceAccountState.creation_requests
            case (True, False):
                return ServiceAccountState.my_keys
            case (True, True):
                return ServiceAccountState.rotation_requests
            case _:
                return None


_STATE_FLAGS: Final[Mapping[ServiceAccountState, Mapping[str, bool]]] = {
    ServiceAccountState.creation_requests: {"is_active": False, "is_key_rotation_requested": False},
    ServiceAccountState.my_keys: {"is_active": True, "is_key_rotation_requested": False},
    ServiceAccountState.rotation_requests: {"is_active": True, "is_key_rotation_requested": True},
}


class ServiceAccountRepository(PrismaTableRepository[object]):
    table_name = "litellm_serviceaccounttable"

    async def get(self, user_id: str) -> ServiceAccount | None:
        row: Final = await self.table.find_unique(where={"user_id": user_id})
        return None if row is None else ServiceAccount.model_validate(row)

    async def list_in_state(
        self, state: ServiceAccountState, owner_id: str | None = None
    ) -> tuple[ServiceAccount, ...]:
        owner_filter: Final = {} if owner_id is None else {"owner_ids": {"has": owner_id}}
        rows: Final = await self.table.find_many(where={**_STATE_FLAGS[state], **owner_filter})
        return tuple(ServiceAccount.model_validate(row) for row in rows)

    async def file_creation_request(self, account: ServiceAccount) -> None:
        """Record `account` as a creation request, pending until approved."""
        fields: Final = {
            **account.model_dump(exclude={"user_id", "created_at", "is_active", "is_key_rotation_requested"}),
            "owner_ids": list(account.owner_ids),
            "requested_models": list(account.requested_models),
        }
        await self.table.upsert(
            where={"user_id": account.user_id},
            data={"create": {"user_id": account.user_id, **fields}, "update": fields},
        )

    async def list_owned_by(self, owner_id: str) -> tuple[ServiceAccount, ...]:
        rows: Final = await self.table.find_many(where={"owner_ids": {"has": owner_id}})
        return tuple(ServiceAccount.model_validate(row) for row in rows)

    async def move_to(self, user_id: str, state: ServiceAccountState, requester: str | None = None) -> None:
        recorded_requester: Final = {} if requester is None else {"requester": requester}
        await self.table.update(where={"user_id": user_id}, data={**_STATE_FLAGS[state], **recorded_requester})

    async def update_request(self, user_id: str, fields: Mapping[str, object]) -> None:
        await self.table.update(where={"user_id": user_id}, data=fields)

    async def delete(self, user_id: str) -> None:
        await self.table.delete(where={"user_id": user_id})

    async def delete_many(self, user_ids: Sequence[str]) -> int:
        return await self.table.delete_many(where={"user_id": {"in": list(user_ids)}})
