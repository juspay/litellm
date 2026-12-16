from __future__ import annotations

from collections.abc import Sequence
from typing import Final, TypeAlias

from litellm.caching.redis_cache import RedisCache
from litellm.integrations.prometheus import PrometheusLogger

REDIS_POOL_METRICS_INTERVAL_SECONDS: Final = 30

RedisPoolSource: TypeAlias = tuple[str, RedisCache]


def emit_redis_pool_metrics(
    *,
    prometheus_logger: PrometheusLogger,
    sources: Sequence[RedisPoolSource],
    pod_worker: str,
) -> None:
    for pool_name, cache in sources:
        prometheus_logger.set_redis_pool_stats(
            pool_name=pool_name,
            pod_worker=pod_worker,
            stats=cache.get_pool_stats(),
        )
