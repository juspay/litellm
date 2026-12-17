import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final

import pytest
from redis import Redis

from litellm.caching.caching import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.router_strategy.observed_load import (
    SYNC_LEASE_KEY,
    ObservedLoadSettings,
    ObservedLoadSync,
    RedisLeaseStore,
    fetch_metrics,
    observed_load_key,
)
from litellm.router_strategy.sticky_routing import StickyPolicy, load_key

pytestmark = pytest.mark.skipif("REDIS_HOST" not in os.environ, reason="requires Redis (REDIS_HOST, REDIS_PORT)")

VLLM_METRICS: Final = b"""vllm:num_requests_running{engine="0"} 7.0
vllm:num_requests_waiting{engine="0"} 2.0
"""


class _MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/metrics":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        _ = self.wfile.write(VLLM_METRICS)

    def log_message(self, format: str, *args: object) -> None:
        return None


@pytest.fixture
def vllm_api_base() -> Iterator[str]:
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _MetricsHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()


@pytest.fixture
def redis_cache() -> Iterator[RedisCache]:
    host: Final = os.environ["REDIS_HOST"]
    port: Final = int(os.environ.get("REDIS_PORT", "6379"))
    with Redis(host=host, port=port) as raw:
        _ = raw.delete(SYNC_LEASE_KEY)
        yield RedisCache(host=host, port=port)
        _ = raw.delete(SYNC_LEASE_KEY)


def _pod(redis_cache: RedisCache) -> ObservedLoadSync:
    settings: Final = ObservedLoadSettings(observed_load_enabled=True, observed_load_ttl=30)
    return ObservedLoadSync(settings, RedisLeaseStore(redis_cache), fetch_metrics)


@pytest.mark.asyncio
async def test_one_pod_scrapes_at_a_time_and_routing_reads_what_it_published(
    redis_cache: RedisCache, vllm_api_base: str
) -> None:
    busy: Final = {
        "model_info": {"id": "a1"},
        "litellm_params": {"model": "hosted_vllm/qwen", "api_base": vllm_api_base},
    }
    idle: Final = {
        "model_info": {"id": "b1"},
        "litellm_params": {"model": "hosted_vllm/qwen", "api_base": "http://idle:1"},
    }
    backend: Final = load_key(busy, "a1")
    leader: Final = _pod(redis_cache)
    follower: Final = _pod(redis_cache)
    for pod in (leader, follower):
        pod.register([(backend, vllm_api_base)])

    try:
        assert await leader.run_once() == 1
        assert await follower.run_once() == 0
        with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ.get("REDIS_PORT", "6379"))) as raw:
            assert raw.get(observed_load_key(backend)) == b"9"
            assert 0 < raw.ttl(observed_load_key(backend)) <= 30

        handler: Final = LeastBusyLoggingHandler(
            router_cache=DualCache(redis_cache=redis_cache),
            stickiness=StickyPolicy(weighted=True),
            choose=lambda found: found[0],
            observed=follower,
        )
        picked: Final = await handler.async_get_available_deployments("group", [busy, idle], sticky_key=None)
        assert picked is idle

        await leader.stop()
        assert await follower.run_once() == 1
    finally:
        await leader.stop()
        await follower.stop()
