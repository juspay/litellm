import threading
from collections.abc import Iterator
from typing import Final

import pytest
from fakeredis import TcpFakeServer
from fastapi import HTTPException
from redis import Redis

from litellm.caching.redis_cache import RedisCache
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints.max_parallel_requests_endpoints import (
    ResetMaxParallelRequestsRequest,
    max_parallel_requests_keys,
    reset_max_parallel_requests,
)
from litellm.proxy.utils import hash_token

_ADMIN: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)


@pytest.fixture
def redis() -> Iterator[tuple[Redis, RedisCache]]:
    server: Final = TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port: Final = server.server_address[1]
    with Redis(host="127.0.0.1", port=port) as raw:
        yield raw, RedisCache(host="127.0.0.1", port=port)
    server.shutdown()


@pytest.fixture
def shared_redis(redis: tuple[Redis, RedisCache], monkeypatch: pytest.MonkeyPatch) -> Redis:
    raw, cache = redis
    monkeypatch.setattr(
        proxy_server.proxy_logging_obj.internal_usage_cache.dual_cache, "redis_cache", cache
    )  # test-quality-ok: the endpoint reads the proxy's shared cache
    return raw


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role", [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY], ids=["internal", "view-only"]
)
async def test_only_a_proxy_admin_can_reset_a_key(shared_redis: Redis, role: LitellmUserRoles) -> None:
    token: Final = hash_token("sk-wedged")
    gauge, _ = max_parallel_requests_keys(token)
    _ = shared_redis.zadd(gauge, {"stale-slot": 1})

    with pytest.raises(HTTPException) as raised:
        _ = await reset_max_parallel_requests(
            ResetMaxParallelRequestsRequest(api_key=token), UserAPIKeyAuth(user_id="u", user_role=role)
        )

    assert raised.value.status_code == 403
    assert shared_redis.exists(gauge) == 1


@pytest.mark.asyncio
async def test_a_reset_clears_the_gauge_and_the_forks_leases_for_that_key_only(shared_redis: Redis) -> None:
    token: Final = hash_token("sk-wedged")
    gauge, fork_leases = max_parallel_requests_keys(token)
    other_gauge, _ = max_parallel_requests_keys(hash_token("sk-other"))
    _ = shared_redis.zadd(gauge, {"stale-slot": 1})
    _ = shared_redis.zadd(fork_leases, {"stale-lease": 2})
    _ = shared_redis.zadd(other_gauge, {"live-slot": 3})

    response: Final = await reset_max_parallel_requests(ResetMaxParallelRequestsRequest(api_key="sk-wedged"), _ADMIN)

    assert response.api_key == token
    assert set(response.deleted_keys) == {gauge, fork_leases}
    assert response.redis_available is True
    assert (shared_redis.exists(gauge), shared_redis.exists(fork_leases), shared_redis.exists(other_gauge)) == (0, 0, 1)


@pytest.mark.asyncio
async def test_a_reset_reports_only_keys_that_existed(shared_redis: Redis) -> None:
    token: Final = hash_token("sk-wedged")
    gauge, _ = max_parallel_requests_keys(token)
    _ = shared_redis.zadd(gauge, {"stale-slot": 1})

    response: Final = await reset_max_parallel_requests(ResetMaxParallelRequestsRequest(api_key=token), _ADMIN)

    assert response.deleted_keys == (gauge,)


@pytest.mark.asyncio
async def test_without_redis_there_is_nothing_shared_to_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        proxy_server.proxy_logging_obj.internal_usage_cache.dual_cache, "redis_cache", None
    )  # test-quality-ok: the endpoint reads the proxy's shared cache

    response: Final = await reset_max_parallel_requests(ResetMaxParallelRequestsRequest(api_key="sk-wedged"), _ADMIN)

    assert (response.deleted_keys, response.redis_available) == ((), False)


def test_the_keys_match_the_limiters_gauge_and_the_forks_lease_set() -> None:
    assert max_parallel_requests_keys("abc") == (
        "{api_key:abc}:max_parallel_requests",
        "{api_key:abc}:max_parallel_requests_leases",
    )
