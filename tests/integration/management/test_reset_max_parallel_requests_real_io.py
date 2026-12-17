import asyncio
import contextvars
import os
from collections.abc import Iterator
from typing import Final

import pytest
from redis import Redis

from litellm.caching.caching import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.management_endpoints.max_parallel_requests_endpoints import (
    ResetMaxParallelRequestsRequest,
    max_parallel_requests_keys,
    reset_max_parallel_requests,
)
from litellm.proxy.utils import InternalUsageCache, hash_token
from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter

pytestmark = pytest.mark.skipif("REDIS_HOST" not in os.environ, reason="requires Redis (REDIS_HOST, REDIS_PORT)")


@pytest.fixture
def redis_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[RedisCache]:
    cache: Final = RedisCache(host=os.environ["REDIS_HOST"], port=int(os.environ.get("REDIS_PORT", "6379")))
    monkeypatch.setattr(proxy_server.proxy_logging_obj.internal_usage_cache.dual_cache, "redis_cache", cache)
    yield cache


@pytest.mark.asyncio
async def test_a_reset_unblocks_a_key_wedged_by_a_slot_that_was_never_released(redis_cache: RedisCache) -> None:
    token: Final = hash_token("sk-wedged-real-io")
    gauge, _ = max_parallel_requests_keys(token)
    key: Final = UserAPIKeyAuth(api_key=token, max_parallel_requests=1)
    usage: Final = InternalUsageCache(DualCache(redis_cache=redis_cache))
    limiter: Final = RustParallelRequestLimiter(internal_usage_cache=usage)

    async def request(call_id: str) -> None:
        await asyncio.create_task(
            limiter.async_pre_call_hook(
                user_api_key_dict=key,
                cache=usage.dual_cache,
                data={"litellm_call_id": call_id, "model": "gpt-4o"},
                call_type="",
            ),
            context=contextvars.Context(),
        )

    with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ.get("REDIS_PORT", "6379"))) as raw:
        _ = raw.delete(gauge)
        now_seconds, _ = raw.time()
        _ = raw.zadd(gauge, {"slot-of-a-killed-pod": now_seconds})

    with pytest.raises(ProxyRateLimitError):
        await request("blocked")

    response: Final = await reset_max_parallel_requests(
        ResetMaxParallelRequestsRequest(api_key=token), UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    )

    assert response.deleted_keys == (gauge,)
    await request("admitted")
