"""Unblock a key wedged by stale max_parallel_requests state (port of the fork's Reset MPR button)."""

from typing import TYPE_CHECKING, Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import ConfigDict, Field, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.redis.stores.rate_limits.types import RateLimitGauge
from litellm.router_strategy.observed_load import store_failures
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from litellm.caching.redis_cache import RedisCache

router: Final = APIRouter()
_REMOVED: Final = TypeAdapter(int)

RESET_MAX_PARALLEL_REQUESTS_ROUTE: Final = "/concurrent_request_logs/reset_mpr"
FORK_LEASE_KEY_SUFFIX: Final = "max_parallel_requests_leases"


class ResetMaxParallelRequestsRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    api_key: str = Field(
        description="The key's hashed token as the Virtual Keys page shows it. A raw sk- key is hashed first."
    )


class ResetMaxParallelRequestsResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    api_key: str = Field(description="The hashed token whose parallel request state was cleared")
    deleted_keys: tuple[str, ...] = Field(description="The Redis keys that existed and were deleted")
    redis_available: bool = Field(
        description="False when the proxy has no Redis, so there was no shared state to clear"
    )


def max_parallel_requests_keys(token: str) -> tuple[str, str]:
    """The key's in-flight gauge, and the lease set fork deployments keep for it, which a reset during or
    after a rolling upgrade from the fork also clears."""
    scope: Final = f"{{api_key:{token}}}"
    return f"{scope}:{RateLimitGauge.suffix}", f"{scope}:{FORK_LEASE_KEY_SUFFIX}"


@router.post(
    RESET_MAX_PARALLEL_REQUESTS_ROUTE,
    response_model=ResetMaxParallelRequestsResponse,
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
)
async def reset_max_parallel_requests(
    request: ResetMaxParallelRequestsRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ResetMaxParallelRequestsResponse:
    """
    Clear a key's max_parallel_requests state so it takes requests again.

    Use it when a key is stuck at its parallel request limit because slots were never released, for
    example after a pod was killed mid-request. It deletes the key's shared in-flight gauge in Redis, and
    the lease set a fork deployment keeps, so the next request starts from zero. Requests still running
    keep going but no longer count against the limit. Proxy admins only.
    """
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Only proxy admins can reset a key's max_parallel_requests state."},
        )
    from litellm.proxy.proxy_server import proxy_logging_obj
    from litellm.proxy.utils import hash_token_if_needed

    token: Final = hash_token_if_needed(request.api_key)
    redis_cache: Final = proxy_logging_obj.internal_usage_cache.dual_cache.redis_cache
    if redis_cache is None:
        return ResetMaxParallelRequestsResponse(api_key=token, deleted_keys=(), redis_available=False)
    deleted: Final = tuple([key for key in max_parallel_requests_keys(token) if await _deleted(redis_cache, key)])
    verbose_proxy_logger.info(
        "max_parallel_requests reset by user_id=%s for token=%s, deleted=%s", user_api_key_dict.user_id, token, deleted
    )
    return ResetMaxParallelRequestsResponse(api_key=token, deleted_keys=deleted, redis_available=True)


async def _deleted(redis_cache: "RedisCache", key: str) -> bool:
    """Whether ``key`` existed and is now gone."""
    try:
        removed: Final = _REMOVED.validate_python(await redis_cache.async_delete_cache(key))
    except store_failures() as e:
        verbose_proxy_logger.warning("max_parallel_requests reset could not delete %s: %s", key, e)
        return False
    return removed > 0
