"""
What issuing a key does to a service account.

A service account holds one usable key at a time. Whenever a key is issued to a user
with a LiteLLM_ServiceAccountTable row, through /key/generate or through approval,
the account becomes active, any pending rotation request is fulfilled, and every
other key it holds is blocked and evicted from the key caches, so the old secret
stops working at once and not only when its cache entry expires.
"""

from typing import TYPE_CHECKING, Final

from litellm.proxy.auth.auth_checks import delete_cache_key_objects
from litellm.proxy.management_helpers.key_settings_audit import with_settings_updated_at
from litellm.repositories.service_account_repository import ServiceAccountRepository, ServiceAccountState
from litellm.repositories.verification_token_repository import VerificationTokenRepository

if TYPE_CHECKING:
    from litellm.proxy.auth.auth_checks import UserApiKeyCache
    from litellm.proxy.utils import PrismaClient, ProxyLogging


async def activate_service_account_key(
    user_id: str | None,
    new_key_token: str | None,
    prisma_client: "PrismaClient",
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging | None",
) -> tuple[str, ...]:
    """Make `new_key_token` (the hashed token) the service account's only usable key.

    Returns the hashed tokens it blocked. Does nothing, and returns no tokens, for a user that is not a
    service account.
    """
    if user_id is None or new_key_token is None:
        return ()
    accounts: Final = ServiceAccountRepository(prisma_client)
    if await accounts.get(user_id) is None:
        return ()
    await accounts.move_to(user_id, ServiceAccountState.my_keys)
    keys: Final = await VerificationTokenRepository(prisma_client).find_by_user_id(user_id)
    superseded: Final = tuple(key.token for key in keys if key.token and key.token != new_key_token and not key.blocked)
    if not superseded:
        return ()
    await VerificationTokenRepository(prisma_client).table.update_many(
        where={"token": {"in": list(superseded)}}, data=with_settings_updated_at({"blocked": True})
    )
    await delete_cache_key_objects(
        hashed_tokens=superseded, user_api_key_cache=user_api_key_cache, proxy_logging_obj=proxy_logging_obj
    )
    return superseded
