import asyncio
import ssl
from typing import Final

import certifi
import pytest

from litellm import Router
from litellm.caching.caching import DualCache
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.router_strategy.observed_load import (
    LocalLeaseStore,
    ObservedLoad,
    ObservedLoadSettings,
    ObservedLoadSync,
    metrics_url,
    observed_load_key,
    parse_observed_load,
    scrape_ssl_context,
)
from litellm.router_strategy.sticky_routing import StickyPolicy, load_key

VLLM_METRICS: Final = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="qwen"} 3.0
vllm:num_requests_running{engine="1",model_name="qwen"} 2.0
vllm:num_requests_waiting{engine="0",model_name="qwen"} 4.0
vllm:num_requests_waiting{engine="1",model_name="qwen"} 1.0
vllm:num_requests_waiting_total 99
"""
SGLANG_METRICS: Final = """sglang:num_running_reqs{tp_rank="0"} 6
sglang:num_running_reqs{tp_rank="1"} 4
sglang:num_queue_reqs{tp_rank="0"} 2
"""


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        ("http://vllm-a:8000/v1/", "http://vllm-a:8000/metrics"),
        ("https://vllm-b.internal/v1", "https://vllm-b.internal/metrics"),
        ("vllm-c:8000/v1", "http://vllm-c:8000/metrics"),
        ("", None),
        (None, None),
        ("ftp://vllm-d/v1", None),
    ],
)
def test_metrics_are_read_from_the_backend_host_root(api_base: object, expected: str | None) -> None:
    assert metrics_url(api_base) == expected


def test_vllm_load_sums_every_engine_and_weighs_waiting_requests() -> None:
    assert parse_observed_load(VLLM_METRICS, 1.0) == ObservedLoad(load=10, running=5, waiting=5, engine="vllm")
    assert parse_observed_load(VLLM_METRICS, 0.5) == ObservedLoad(load=8, running=5, waiting=5, engine="vllm")


def test_sglang_load_takes_the_busiest_replica() -> None:
    assert parse_observed_load(SGLANG_METRICS, 1.0) == ObservedLoad(load=8, running=6, waiting=2, engine="sglang")


@pytest.mark.parametrize("text", ["", "# only comments\n", "other_metric 5\n", "vllm:num_requests_running{} nan-ish\n"])
def test_a_page_without_load_metrics_has_no_observed_load(text: str) -> None:
    assert parse_observed_load(text, 1.0) is None


def test_settings_follow_the_forks_clamping_so_an_odd_config_still_boots() -> None:
    settings: Final = ObservedLoadSettings.model_validate(
        {
            "observed_load_enabled": True,
            "observed_load_poll_interval": 0.2,
            "observed_load_ttl": 0,
            "observed_load_timeout": "soon",
            "observed_load_waiting_weight": -3,
            "imbalance_threshold": 2,
        }
    )

    assert settings.observed_load_enabled is True
    assert settings.observed_load_poll_interval == 1.0
    assert settings.observed_load_ttl == 1
    assert settings.observed_load_timeout == 1.0
    assert settings.observed_load_waiting_weight == 0.0
    assert ObservedLoadSettings().observed_load_enabled is False


@pytest.mark.parametrize(
    ("poll_interval", "ttl", "lease_ttl"), [(5.0, 15, 15), (20.0, 15, 60), (1.0, 2, 10)], ids=["ttl", "poll", "floor"]
)
def test_the_lease_outlives_a_round_and_the_published_values(poll_interval: float, ttl: int, lease_ttl: int) -> None:
    settings: Final = ObservedLoadSettings(observed_load_poll_interval=poll_interval, observed_load_ttl=ttl)
    assert settings.lease_ttl == lease_ttl


class _Store:
    def __init__(self, leads: bool = True, lease_error: bool = False) -> None:
        self.leads: bool = leads
        self.lease_error: Final = lease_error
        self.published: dict[str, tuple[int, int]] = {}  # mutable-ok: what the sync wrote
        self.released: list[str] = []  # mutable-ok: lease owners handed back

    async def acquire(self, owner: str, ttl: int) -> bool:
        if self.lease_error:
            raise ConnectionError("redis is down")
        return self.leads

    async def release(self, owner: str) -> None:
        self.released.append(owner)

    async def publish(self, key: str, value: int, ttl: int) -> None:
        self.published[key] = (value, ttl)


class _Clock:
    def __init__(self) -> None:
        self.now: float = 1000.0

    def __call__(self) -> float:
        return self.now


def _fetch_from(pages: dict[str, str]):
    async def fetch(url: str, timeout: float) -> str:
        if url not in pages:
            raise ConnectionError(f"cannot reach {url}")
        return pages[url]

    return fetch


def _sync(store: _Store, pages: dict[str, str], clock: _Clock | None = None) -> ObservedLoadSync:
    settings: Final = ObservedLoadSettings(observed_load_enabled=True, observed_load_ttl=15)
    return ObservedLoadSync(settings, store, _fetch_from(pages), clock or _Clock())


@pytest.mark.asyncio
async def test_the_leader_publishes_each_reachable_backend_and_skips_the_others() -> None:
    store: Final = _Store()
    sync: Final = _sync(
        store,
        {"http://vllm-a:8000/metrics": VLLM_METRICS, "http://vllm-b:8000/metrics": "no load here\n"},
    )
    sync.register(
        [("backend:a", "http://vllm-a:8000/v1"), ("backend:b", "http://vllm-b:8000/v1"), ("backend:c", "http://down:1")]
    )

    assert await sync.run_once() == 1
    assert store.published == {observed_load_key("backend:a"): (10, 15)}


@pytest.mark.asyncio
async def test_a_pod_without_the_lease_does_not_scrape() -> None:
    store: Final = _Store(leads=False)
    sync: Final = _sync(store, {"http://vllm-a:8000/metrics": VLLM_METRICS})
    sync.register([("backend:a", "http://vllm-a:8000/v1")])

    assert await sync.run_once() == 0
    assert store.published == {}


@pytest.mark.asyncio
async def test_a_lease_error_still_scrapes_so_routing_keeps_fresh_load() -> None:
    store: Final = _Store(lease_error=True)
    sync: Final = _sync(store, {"http://vllm-a:8000/metrics": VLLM_METRICS})
    sync.register([("backend:a", "http://vllm-a:8000/v1")])

    assert await sync.run_once() == 1


def test_a_backend_routing_stopped_seeing_is_no_longer_scraped() -> None:
    clock: Final = _Clock()
    sync: Final = _sync(_Store(), {}, clock)
    sync.register([("backend:a", "http://vllm-a:8000/v1"), ("backend:b", "http://vllm-b:8000/v1")])
    clock.now += 50
    sync.register([("backend:b", "http://vllm-b:8000/v1")])
    clock.now += 20

    assert sync.backends() == (("backend:b", "http://vllm-b:8000/v1"),)


@pytest.mark.asyncio
async def test_stopping_cancels_the_loop_and_hands_the_lease_back() -> None:
    store: Final = _Store()
    sync: Final = _sync(store, {"http://vllm-a:8000/metrics": VLLM_METRICS})
    sync.register([("backend:a", "http://vllm-a:8000/v1")])

    sync.ensure_running()
    sync.ensure_running()
    for _ in range(20):
        await asyncio.sleep(0)
        if store.published:
            break
    await sync.stop()

    assert store.published[observed_load_key("backend:a")] == (10, 15)
    assert len(store.released) == 1


def test_mtls_scraping_trusts_the_configured_ca_without_a_hostname_check() -> None:
    plain: Final = scrape_ssl_context({})
    mtls: Final = scrape_ssl_context({"SSL_CERT_FILE": certifi.where()})

    assert plain.check_hostname is True
    assert mtls.check_hostname is False
    assert mtls.verify_mode == ssl.CERT_REQUIRED


def _backend(deployment_id: str, api_base: str) -> dict[str, object]:
    return {"model_info": {"id": deployment_id}, "litellm_params": {"model": "hosted_vllm/qwen", "api_base": api_base}}


@pytest.mark.asyncio
async def test_routing_prefers_the_backends_own_load_over_this_proxys_in_flight_count() -> None:
    cache: Final = DualCache()
    store: Final = LocalLeaseStore(cache.in_memory_cache)
    sync: Final = ObservedLoadSync(ObservedLoadSettings(observed_load_enabled=True), store, _fetch_from({}))
    handler: Final = LeastBusyLoggingHandler(
        router_cache=cache,
        stickiness=StickyPolicy(weighted=True),
        choose=lambda found: found[0],
        observed=sync,
    )
    deployments: Final = [_backend("a1", "http://vllm-x:8000/v1"), _backend("b1", "http://vllm-y:8000/v1")]
    busy_backend: Final = load_key(deployments[0], "a1")
    await store.publish(observed_load_key(busy_backend), 12, 15)

    picked: Final = await handler.async_get_available_deployments("group", deployments, sticky_key=None)
    sync_picked: Final = handler.get_available_deployments("group", deployments, sticky_key=None)
    await sync.stop()

    assert picked is deployments[1]
    assert sync_picked is deployments[1]
    assert {key for key, _ in sync.backends()} == {busy_backend, load_key(deployments[1], "b1")}


@pytest.mark.parametrize(
    ("strategy", "attribute", "args", "scrapes"),
    [
        ("sticky-least-busy-weighted", "sticky_leastbusy_weighted_logger", {"observed_load_enabled": True}, True),
        ("sticky-least-busy-weighted", "sticky_leastbusy_weighted_logger", {}, False),
        ("sticky-least-busy", "sticky_leastbusy_logger", {"observed_load_enabled": True}, False),
    ],
    ids=["weighted-enabled", "weighted-default", "unweighted"],
)
def test_only_the_weighted_strategy_with_the_flag_scrapes(
    strategy: str, attribute: str, args: dict[str, object], scrapes: bool
) -> None:
    router: Final = Router(
        model_list=[{"model_name": "g", "litellm_params": {"model": "openai/m", "api_key": "sk-test"}}],
        routing_strategy=strategy,  # pyright: ignore[reportArgumentType]  # names as a config file spells them
        routing_strategy_args=args,
    )
    selector: Final[object] = getattr(router, attribute)  # pyright: ignore[reportAny]  # the router serves strategy selectors as dynamic legacy attributes

    assert isinstance(selector, LeastBusyLoggingHandler)
    assert (selector.observed is not None) is scrapes


@pytest.mark.asyncio
async def test_retiring_the_selector_hands_the_scrape_lease_back() -> None:
    store: Final = _Store()
    sync: Final = _sync(store, {})
    handler: Final = LeastBusyLoggingHandler(
        router_cache=DualCache(), stickiness=StickyPolicy(weighted=True), observed=sync
    )
    sync.ensure_running()

    handler.retire()
    for _ in range(20):
        await asyncio.sleep(0)
        if store.released:
            break

    assert len(store.released) == 1


class _SharedRedis:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}  # mutable-ok: the fake Redis keyspace

    def increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        self.counts[key] = max(0, self.counts.get(key, 0) + value)
        return self.counts[key]

    async def async_increment_with_floor(self, key: str, value: int, ttl: int) -> int:
        return self.increment_with_floor(key, value, ttl)

    def batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        return tuple(self.counts.get(key) for key in key_list)

    async def async_batch_get_counts(self, key_list: list[str]) -> tuple[int | None, ...]:
        return self.batch_get_counts(key_list)


@pytest.mark.asyncio
async def test_with_redis_every_pod_routes_on_the_load_the_leader_published() -> None:
    redis: Final = _SharedRedis()
    cache: Final = DualCache(redis_cache=redis)  # pyright: ignore[reportArgumentType]  # duck-typed Redis double
    sync: Final = ObservedLoadSync(
        ObservedLoadSettings(observed_load_enabled=True), _Store(leads=False), _fetch_from({})
    )
    handler: Final = LeastBusyLoggingHandler(
        router_cache=cache, stickiness=StickyPolicy(weighted=True), choose=lambda found: found[0], observed=sync
    )
    deployments: Final = [_backend("a1", "http://vllm-x:8000/v1"), _backend("b1", "http://vllm-y:8000/v1")]
    redis.counts[observed_load_key(load_key(deployments[0], "a1"))] = 12

    async_pick: Final = await handler.async_get_available_deployments("group", deployments, sticky_key=None)
    sync_pick: Final = handler.get_available_deployments("group", deployments, sticky_key=None)
    await sync.stop()

    assert async_pick is deployments[1]
    assert sync_pick is deployments[1]
