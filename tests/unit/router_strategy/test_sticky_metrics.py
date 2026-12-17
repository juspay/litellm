import uuid
from typing import Final

import pytest
from prometheus_client import REGISTRY

from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.router_strategy.sticky_metrics import api_base_label
from litellm.router_strategy.sticky_routing import StickyPolicy, load_key, ring_owner

IDS: Final = ("dep-a", "dep-b", "dep-c")
HEALTHY: Final = [{"model_info": {"id": deployment_id}} for deployment_id in IDS]


def _group() -> str:
    return f"group-{uuid.uuid4().hex}"


def _key_owned_by(deployment_id: str) -> str:
    return next(f"key-{index}" for index in range(1000) if ring_owner(IDS, (150,) * 3, f"key-{index}") == deployment_id)


def _decisions(group: str, deployment_id: str, decision: str) -> float:
    labels: Final = {"model_group": group, "deployment_id": deployment_id, "decision": decision}
    return (
        REGISTRY.get_sample_value(
            "litellm_sticky_routing_decisions_total", {**labels, "strategy": "consistent_hashing"}
        )
        or 0.0
    )


def _seen_load(group: str, deployment_id: str) -> float | None:
    return REGISTRY.get_sample_value(
        "litellm_sticky_routing_redis_count", {"model_group": group, "deployment_id": deployment_id}
    )


def _start(handler: LeastBusyLoggingHandler, group: str, deployment_id: str, call_id: str) -> None:
    handler.log_pre_api_call(
        model="m",
        messages=[],
        kwargs={
            "litellm_params": {"metadata": {"model_group": group}, "model_info": {"id": deployment_id}},
            "litellm_call_id": call_id,
        },
    )


def _sticky(cache: DualCache | None = None) -> LeastBusyLoggingHandler:
    return LeastBusyLoggingHandler(
        router_cache=cache or DualCache(), stickiness=StickyPolicy(), choose=lambda indexes: indexes[0]
    )


def test_a_kept_conversation_counts_as_sticky_and_publishes_the_loads_it_saw() -> None:
    group: Final = _group()
    handler: Final = _sticky()
    _start(handler, group, "dep-b", "call-1")

    _ = handler.get_available_deployments(group, HEALTHY, sticky_key=_key_owned_by("dep-a"))

    assert _decisions(group, "dep-a", "sticky") == 1
    assert [_seen_load(group, deployment_id) for deployment_id in IDS] == [0, 1, 0]


def test_an_overloaded_conversation_counts_the_override_and_the_least_busy_pick() -> None:
    group: Final = _group()
    handler: Final = _sticky()
    _start(handler, group, "dep-a", "call-1")
    _start(handler, group, "dep-a", "call-2")

    _ = handler.get_available_deployments(group, HEALTHY, sticky_key=_key_owned_by("dep-a"))

    assert _decisions(group, "dep-a", "override") == 1
    assert _decisions(group, "dep-b", "least_busy") == 1
    assert _decisions(group, "dep-a", "sticky") == 0


def test_a_request_without_a_key_counts_only_the_least_busy_pick() -> None:
    group: Final = _group()

    _ = _sticky().get_available_deployments(group, HEALTHY, sticky_key=None)

    assert _decisions(group, "dep-a", "least_busy") == 1
    assert _decisions(group, "dep-a", "override") == 0


def test_plain_least_busy_publishes_no_sticky_metrics() -> None:
    group: Final = _group()

    _ = LeastBusyLoggingHandler(router_cache=DualCache()).get_available_deployments(group, HEALTHY)

    assert _seen_load(group, "dep-a") is None


class _UnreadableRedis:
    def increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        raise ConnectionError("redis is down")

    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        raise ConnectionError("redis is down")

    async def async_batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        raise ConnectionError("redis is down")


@pytest.mark.asyncio
async def test_unreadable_shared_counts_are_counted_as_a_fallback() -> None:
    group: Final = _group()
    cache: Final = DualCache(in_memory_cache=InMemoryCache(), redis_cache=_UnreadableRedis())  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    labels: Final = {"model_group": group, "reason": "redis_unavailable", "strategy": "consistent_hashing"}

    _ = _sticky(cache).get_available_deployments(group, HEALTHY, sticky_key=None)
    _ = await _sticky(cache).async_get_available_deployments(group, HEALTHY, sticky_key=None)

    assert REGISTRY.get_sample_value("litellm_sticky_routing_fallback_total", labels) == 2


def test_plain_least_busy_does_not_count_a_sticky_fallback() -> None:
    group: Final = _group()
    cache: Final = DualCache(in_memory_cache=InMemoryCache(), redis_cache=_UnreadableRedis())  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    labels: Final = {"model_group": group, "reason": "redis_unavailable", "strategy": "consistent_hashing"}

    _ = LeastBusyLoggingHandler(router_cache=cache).get_available_deployments(group, HEALTHY)

    assert REGISTRY.get_sample_value("litellm_sticky_routing_fallback_total", labels) is None


def _weighted_value(name: str, labels: dict[str, str]) -> float | None:
    return REGISTRY.get_sample_value(name, labels)


def test_a_weighted_pick_publishes_under_the_weighted_names_with_what_it_compared() -> None:
    group: Final = _group()
    handler: Final = LeastBusyLoggingHandler(
        router_cache=DualCache(), stickiness=StickyPolicy(weighted=True), choose=lambda indexes: indexes[0]
    )
    deployments: Final = [
        {"model_info": {"id": deployment_id, "sticky_weight": weight}}
        for deployment_id, weight in zip(IDS, (2, 1, 1), strict=True)
    ]
    for call in range(4):
        _start(handler, group, "dep-a", f"call-{call}")

    _ = handler.get_available_deployments(group, deployments, sticky_key=None)

    per_deployment: Final = {"model_group": group, "deployment_id": "dep-a"}
    assert _weighted_value("litellm_sticky_weighted_deployment_weight", per_deployment) == 2
    assert _weighted_value("litellm_sticky_weighted_normalized_load", per_deployment) == 2
    assert _weighted_value("litellm_sticky_weighted_routing_redis_count", per_deployment) == 4
    assert _weighted_value("litellm_sticky_weighted_reference_load", {"model_group": group}) == (2 / 3) / 2
    assert _weighted_value("litellm_sticky_weighted_threshold_load", {"model_group": group}) == 1.5
    assert _weighted_value("litellm_sticky_weighted_effective_imbalance_threshold", {"model_group": group}) == 1.5
    assert _weighted_value("litellm_sticky_weighted_healthy_deployments_count", {"model_group": group}) == 3
    decision: Final = {
        **per_deployment,
        "deployment_id": "dep-b",
        "decision": "least_busy",
        "strategy": "consistent_hashing",
    }
    assert _weighted_value("litellm_sticky_weighted_routing_decisions_total", decision) == 1
    assert _decisions(group, "dep-b", "least_busy") == 0


def test_unweighted_sticky_publishes_no_weighted_metrics() -> None:
    group: Final = _group()

    _ = _sticky().get_available_deployments(group, HEALTHY, sticky_key=None)

    assert _weighted_value("litellm_sticky_weighted_healthy_deployments_count", {"model_group": group}) is None


def _backend_info(group: str, deployment_id: str, model: str, api_base: str, key: str, source: str) -> float | None:
    labels: Final = {
        "model_group": group,
        "deployment_id": deployment_id,
        "litellm_model": model,
        "api_base": api_base,
        "load_key": key,
        "load_key_source": source,
    }
    return REGISTRY.get_sample_value("litellm_sticky_weighted_backend_info", labels)


def test_a_weighted_pick_labels_each_backend_it_routed_over() -> None:
    group: Final = _group()
    deployments: Final = [
        {
            "model_info": {"id": "a1"},
            "litellm_params": {"model": "hosted_vllm/qwen", "api_base": "http://Vllm-A:8000/v1/"},
        },
        {"model_info": {"id": "b1", "sticky_load_key": "pool-1"}, "litellm_params": {"model": "hosted_vllm/qwen"}},
        {"model_info": {"id": "c1"}, "litellm_params": {"model": "openai/gpt"}},
    ]
    handler: Final = LeastBusyLoggingHandler(router_cache=DualCache(), stickiness=StickyPolicy(weighted=True))

    _ = handler.get_available_deployments(group, deployments, sticky_key=None)

    backend_key: Final = load_key(deployments[0], "a1")
    assert (
        _backend_info(group, "a1", "hosted_vllm/qwen", "http://vllm-a:8000/v1", backend_key, "backend_model_api_base")
        == 1
    )
    assert _backend_info(group, "b1", "hosted_vllm/qwen", "unknown", "explicit:pool-1", "explicit") == 1
    assert _backend_info(group, "c1", "openai/gpt", "unknown", "deployment:c1", "deployment_id") == 1


def test_a_backend_that_leaves_the_group_is_no_longer_labelled() -> None:
    group: Final = _group()
    kept: Final = {"model_info": {"id": "a1", "load_key": "pool-a"}, "litellm_params": {"model": "m"}}
    removed: Final = {"model_info": {"id": "b1", "load_key": "pool-b"}, "litellm_params": {"model": "m"}}
    handler: Final = LeastBusyLoggingHandler(router_cache=DualCache(), stickiness=StickyPolicy(weighted=True))

    _ = handler.get_available_deployments(group, [kept, removed], sticky_key=None)
    _ = handler.get_available_deployments(group, [kept], sticky_key=None)

    assert _backend_info(group, "a1", "m", "unknown", "explicit:pool-a", "explicit") == 1
    assert _backend_info(group, "b1", "m", "unknown", "explicit:pool-b", "explicit") is None


@pytest.mark.parametrize(
    ("api_base", "label"),
    [
        ("http://Vllm:8000/v1/", "http://vllm:8000/v1"),
        ("vllm:8000/v1", "http://vllm:8000/v1"),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
        ("https://vllm.internal", "https://vllm.internal"),
        (None, "unknown"),
        ("", "unknown"),
    ],
)
def test_an_api_base_label_reads_the_same_however_it_was_written(api_base: str | None, label: str) -> None:
    assert api_base_label(api_base) == label
