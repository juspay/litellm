from __future__ import annotations

import pytest
from prometheus_client import REGISTRY

import litellm
from litellm.caching.redis_cache import RedisCache
from litellm.integrations.prometheus import PrometheusLogger
from litellm.proxy.common_utils.redis_pool_metrics import emit_redis_pool_metrics
from litellm.types.caching import RedisPoolStat
from litellm.types.integrations.prometheus import PrometheusMetricLabels


class FakePool:
    def __init__(self, max_connections: int, active_connections: int) -> None:
        self.max_connections = max_connections
        self._in_use_connections = set(range(active_connections))


class FakeClient:
    def __init__(self, pool: FakePool) -> None:
        self.connection_pool = pool


def _clear_prometheus_registry() -> None:
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]
        REGISTRY.unregister(collector)


@pytest.fixture(autouse=True)
def reset_prometheus(monkeypatch: pytest.MonkeyPatch):
    _clear_prometheus_registry()
    monkeypatch.setattr(litellm, "prometheus_metrics_config", None)
    monkeypatch.setattr(litellm, "prometheus_exclude_metrics", None)
    monkeypatch.setattr(litellm, "prometheus_exclude_labels", None)
    monkeypatch.setattr(litellm, "custom_prometheus_metadata_labels", ["metadata.department"])
    monkeypatch.setattr(litellm, "custom_prometheus_tags", ["prod"])
    yield
    _clear_prometheus_registry()


def test_redis_pool_metric_labels_exclude_global_custom_labels() -> None:
    expected = ["pool_name", "pool_type", "pod_worker"]

    assert PrometheusMetricLabels.get_labels("litellm_redis_pool_active_connections") == expected
    assert PrometheusMetricLabels.get_labels("litellm_redis_pool_max_connections") == expected


def test_emit_redis_pool_metrics_sets_active_and_max_connection_values() -> None:
    cache = object.__new__(RedisCache)
    setattr(cache, "redis_client", FakeClient(FakePool(max_connections=12, active_connections=3)))
    setattr(cache, "redis_async_client", FakeClient(FakePool(max_connections=20, active_connections=7)))
    setattr(cache, "async_redis_conn_pool", FakePool(max_connections=99, active_connections=99))

    prometheus_logger = PrometheusLogger()
    emit_redis_pool_metrics(
        prometheus_logger=prometheus_logger,
        sources=(("global", cache),),
        pod_worker="pod-a",
    )

    sync_labels = {"pool_name": "global", "pool_type": "sync", "pod_worker": "pod-a"}
    async_labels = {"pool_name": "global", "pool_type": "async", "pod_worker": "pod-a"}

    assert REGISTRY.get_sample_value("litellm_redis_pool_active_connections", sync_labels) == 3
    assert REGISTRY.get_sample_value("litellm_redis_pool_max_connections", sync_labels) == 12
    assert REGISTRY.get_sample_value("litellm_redis_pool_active_connections", async_labels) == 7
    assert REGISTRY.get_sample_value("litellm_redis_pool_max_connections", async_labels) == 20


def test_set_redis_pool_stats_accepts_typed_stats() -> None:
    prometheus_logger = PrometheusLogger()
    prometheus_logger.set_redis_pool_stats(
        pool_name="router",
        pod_worker="pod-b",
        stats=(RedisPoolStat(kind="sync", max_connections=4, active_connections=1),),
    )

    labels = {"pool_name": "router", "pool_type": "sync", "pod_worker": "pod-b"}
    assert REGISTRY.get_sample_value("litellm_redis_pool_active_connections", labels) == 1
    assert REGISTRY.get_sample_value("litellm_redis_pool_max_connections", labels) == 4
