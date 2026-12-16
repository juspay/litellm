from __future__ import annotations

from litellm.caching.redis_cache import RedisCache
from litellm.types.caching import RedisPoolStat


class FakePool:
    def __init__(self, max_connections: int, active_connections: int) -> None:
        self.max_connections = max_connections
        self._in_use_connections = set(range(active_connections))


class FakeClient:
    def __init__(self, pool: FakePool | None) -> None:
        self.connection_pool = pool


class FakeClientWithoutPool:
    pass


def _cache_with(
    *,
    sync_client: object,
    async_client: object | None = None,
    async_pool: FakePool | None = None,
) -> RedisCache:
    cache = object.__new__(RedisCache)
    setattr(cache, "redis_client", sync_client)
    setattr(cache, "redis_async_client", async_client)
    setattr(cache, "async_redis_conn_pool", async_pool)
    return cache


def test_get_pool_stats_reports_sync_and_fallback_async_pools() -> None:
    cache = _cache_with(
        sync_client=FakeClient(FakePool(max_connections=12, active_connections=3)),
        async_client=None,
        async_pool=FakePool(max_connections=20, active_connections=7),
    )

    assert cache.get_pool_stats() == (
        RedisPoolStat(kind="sync", max_connections=12, active_connections=3),
        RedisPoolStat(kind="async", max_connections=20, active_connections=7),
    )


def test_get_pool_stats_prefers_initialized_async_client_pool() -> None:
    cache = _cache_with(
        sync_client=FakeClient(FakePool(max_connections=4, active_connections=1)),
        async_client=FakeClient(FakePool(max_connections=8, active_connections=2)),
        async_pool=FakePool(max_connections=99, active_connections=99),
    )

    assert cache.get_pool_stats() == (
        RedisPoolStat(kind="sync", max_connections=4, active_connections=1),
        RedisPoolStat(kind="async", max_connections=8, active_connections=2),
    )


def test_get_pool_stats_ignores_clients_without_connection_pools() -> None:
    cache = _cache_with(
        sync_client=FakeClientWithoutPool(),
        async_client=FakeClientWithoutPool(),
        async_pool=None,
    )

    assert cache.get_pool_stats() == ()


def test_get_pool_stats_does_not_initialize_lazy_async_client() -> None:
    cache = _cache_with(
        sync_client=FakeClient(FakePool(max_connections=2, active_connections=1)),
        async_client=None,
        async_pool=FakePool(max_connections=3, active_connections=2),
    )

    assert cache.get_pool_stats() == (
        RedisPoolStat(kind="sync", max_connections=2, active_connections=1),
        RedisPoolStat(kind="async", max_connections=3, active_connections=2),
    )
    assert cache.redis_async_client is None
