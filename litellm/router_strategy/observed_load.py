"""Observed backend load for ``sticky-least-busy-weighted``.

The router's own in-flight counts only see traffic that went through this proxy. When enabled, one pod
at a time (holding a Redis lease) scrapes each backend's vLLM or SGLang ``/metrics`` endpoint and
publishes running plus weighted waiting requests per backend load key, and routing uses that number
in place of the in-flight count while it is fresh. The Redis keys match the fork's, so fork pods and
these pods share one leader and one set of values during a rolling upgrade.
"""

import asyncio
import contextlib
import functools
import os
import ssl
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias
from urllib.parse import urlparse, urlunparse

import httpx
from pydantic import BaseModel, ConfigDict, field_validator

from litellm import _crash_marks
from litellm._logging import verbose_router_logger
from litellm.caching.redis_cache import RedisCircuitBreakerOpenError

if TYPE_CHECKING:
    from litellm.caching.redis_cache import RedisCache

OBSERVED_LOAD_KEY_PREFIX: Final = "sticky_lb_weighted:observed_load:"
SYNC_LEASE_KEY: Final = "sticky_lb_weighted:observed_load_sync:lock"
_FAILURE_LOG_INTERVAL_SECONDS: Final = 60.0

_ACQUIRE_OR_RENEW_LUA: Final = """
if redis.call('SET', KEYS[1], ARGV[1], 'NX', 'EX', ARGV[2]) then return 1 end
if redis.call('GET', KEYS[1]) == ARGV[1] then redis.call('EXPIRE', KEYS[1], ARGV[2]) return 1 end
return 0
"""
_RELEASE_LUA: Final = "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end return 0"
_PUBLISH_LUA: Final = "return redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])"


_FETCH_FAILURES: Final = (httpx.HTTPError, httpx.InvalidURL, OSError, TimeoutError)


@functools.cache
def store_failures() -> tuple[type[Exception], ...]:
    """What a lease or value write can raise. redis is an optional dependency, so its errors join only
    when it is installed."""
    try:
        from redis.exceptions import RedisError
    except ImportError:
        return (RedisCircuitBreakerOpenError, OSError, TimeoutError)
    return (RedisError, RedisCircuitBreakerOpenError, OSError, TimeoutError)


def _at_least(value: object, default: float, minimum: float) -> float:
    try:
        parsed: Final = float(value)  # pyright: ignore[reportArgumentType]  # any config value; non-numbers fall back
    except (TypeError, ValueError):
        return default
    return max(parsed, minimum)


class ObservedLoadSettings(BaseModel):
    """The fork's ``observed_load_*`` keys of ``routing_strategy_args``. Out-of-range values are clamped
    and non-numbers fall back to the default, as the fork did, so an odd config never stops a boot."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    observed_load_enabled: bool = False
    observed_load_poll_interval: float = 5.0
    observed_load_ttl: int = 15
    observed_load_timeout: float = 1.0
    observed_load_waiting_weight: float = 1.0

    @field_validator("observed_load_enabled", mode="before")
    @classmethod
    def _enabled(cls, value: object) -> bool:
        return bool(value)

    @field_validator("observed_load_poll_interval", mode="before")
    @classmethod
    def _poll_interval(cls, value: object) -> float:
        return _at_least(value, 5.0, 1.0)

    @field_validator("observed_load_ttl", mode="before")
    @classmethod
    def _ttl(cls, value: object) -> int:
        return int(_at_least(value, 15, 1))

    @field_validator("observed_load_timeout", mode="before")
    @classmethod
    def _timeout(cls, value: object) -> float:
        return _at_least(value, 1.0, 0.1)

    @field_validator("observed_load_waiting_weight", mode="before")
    @classmethod
    def _waiting_weight(cls, value: object) -> float:
        return _at_least(value, 1.0, 0.0)

    @property
    def lease_ttl(self) -> int:
        return max(int(self.observed_load_poll_interval * 3), self.observed_load_ttl, 10)


@dataclass(frozen=True, slots=True)
class ObservedLoad:
    load: int
    running: int
    waiting: int
    engine: Literal["vllm", "sglang"]


def observed_load_key(load_key: str) -> str:
    return f"{OBSERVED_LOAD_KEY_PREFIX}{load_key}"


def metrics_url(api_base: object) -> str | None:
    """The ``/metrics`` URL on the backend's host, whatever path its ``api_base`` carries."""
    base: Final = "" if api_base is None else str(api_base).strip().rstrip("/")
    if not base:
        return None
    parsed: Final = urlparse(base if "://" in base else f"http://{base}")
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return urlunparse((parsed.scheme, parsed.netloc, "/metrics", "", "", ""))


def _metric_values(metrics_text: str, name: str) -> tuple[float, ...]:
    samples: Final = (line.split() for line in metrics_text.splitlines() if line.startswith((f"{name}{{", f"{name} ")))
    return tuple(float(fields[1]) for fields in samples if len(fields) >= 2 and _is_number(fields[1]))


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def parse_observed_load(metrics_text: str, waiting_weight: float) -> ObservedLoad | None:
    """Running plus weighted waiting requests. vLLM's per-engine gauges add up, while SGLang reports one
    value per replica, so it takes the max."""
    vllm_running: Final = _metric_values(metrics_text, "vllm:num_requests_running")
    vllm_waiting: Final = _metric_values(metrics_text, "vllm:num_requests_waiting")
    if vllm_running or vllm_waiting:
        return _observed(int(sum(vllm_running)), int(sum(vllm_waiting)), waiting_weight, "vllm")
    sglang_running: Final = _metric_values(metrics_text, "sglang:num_running_reqs")
    sglang_waiting: Final = _metric_values(metrics_text, "sglang:num_queue_reqs")
    if sglang_running or sglang_waiting:
        return _observed(
            int(max(sglang_running, default=0)), int(max(sglang_waiting, default=0)), waiting_weight, "sglang"
        )
    return None


def _observed(running: int, waiting: int, waiting_weight: float, engine: Literal["vllm", "sglang"]) -> ObservedLoad:
    return ObservedLoad(max(0, round(running + waiting_weight * waiting)), running, waiting, engine)


def scrape_ssl_context(environ: Mapping[str, str] = os.environ) -> ssl.SSLContext:
    """``SSL_CERT_FILE`` as the CA bundle and ``SSL_CERTIFICATE`` as the client certificate for mTLS.
    Backends are scraped by pod address, so their certificate's hostname is not checked."""
    ca_file: Final = environ.get("SSL_CERT_FILE") or ""
    client_cert: Final = environ.get("SSL_CERTIFICATE") or ""
    if not ca_file and not client_cert:
        return ssl.create_default_context()
    context: Final = ssl.create_default_context(cafile=ca_file if os.path.exists(ca_file) else None)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_REQUIRED
    if os.path.exists(client_cert):
        context.load_cert_chain(certfile=client_cert)
    return context


class ValueCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: object, *, ttl: float) -> None: ...


class LeaseStore(Protocol):
    async def acquire(self, owner: str, ttl: int) -> bool: ...

    async def release(self, owner: str) -> None: ...

    async def publish(self, key: str, value: int, ttl: int) -> None: ...


class RedisLeaseStore:
    """The lease and the published values in Redis, namespaced like every other router key."""

    def __init__(self, redis_cache: "RedisCache") -> None:
        self._redis: Final = redis_cache

    async def acquire(self, owner: str, ttl: int) -> bool:
        return await self._redis.async_register_script(_ACQUIRE_OR_RENEW_LUA)((SYNC_LEASE_KEY,), (owner, ttl)) == 1

    async def release(self, owner: str) -> None:
        _ = await self._redis.async_register_script(_RELEASE_LUA)((SYNC_LEASE_KEY,), (owner,))

    async def publish(self, key: str, value: int, ttl: int) -> None:
        _ = await self._redis.async_register_script(_PUBLISH_LUA)((key,), (value, ttl))


Fetch: TypeAlias = Callable[[str, float], Awaitable[str]]


class LocalLeaseStore:
    """Without Redis there is one pod to lead, and values live in the router's in-memory cache."""

    def __init__(self, cache: ValueCache) -> None:
        self._cache: Final = cache

    async def acquire(self, owner: str, ttl: int) -> bool:
        return True

    async def release(self, owner: str) -> None:
        return None

    async def publish(self, key: str, value: int, ttl: int) -> None:
        self._cache.set_cache(key, value, ttl=ttl)


class ObservedLoadSync:
    """Scrapes the backends routing has seen, on one pod at a time. Backends routing stops seeing are
    dropped after a while, so a removed deployment is no longer scraped."""

    def __init__(
        self,
        settings: ObservedLoadSettings,
        store: LeaseStore,
        fetch: Fetch,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings: Final = settings
        self._store: Final = store
        self._fetch: Final = fetch
        self._clock: Final = clock
        self._owner: Final = uuid.uuid4().hex
        self._backends: Mapping[str, tuple[str, float]] = MappingProxyType({})
        self._last_failure_log: Mapping[str, float] = MappingProxyType({})
        self._task: asyncio.Task[None] | None = None

    @property
    def _stale_after(self) -> float:
        return max(self.settings.observed_load_ttl * 4, self.settings.observed_load_poll_interval * 3, 60)

    def register(self, backends: Iterable[tuple[str, str]]) -> None:
        now: Final = self._clock()
        seen: Final = {load_key: (api_base, now) for load_key, api_base in backends}
        self._backends = MappingProxyType({**self._backends, **seen})

    def backends(self) -> tuple[tuple[str, str], ...]:
        now: Final = self._clock()
        live: Final = {key: entry for key, entry in self._backends.items() if now - entry[1] <= self._stale_after}
        self._backends = MappingProxyType(live)
        return tuple((key, api_base) for key, (api_base, _) in sorted(live.items()))

    async def _leads(self) -> bool:
        """Whether this pod scrapes this round. A lease error scrapes anyway, as the fork did, since a
        duplicate scrape only rewrites the same values."""
        try:
            return await self._store.acquire(self._owner, self.settings.lease_ttl)
        except store_failures() as e:
            verbose_router_logger.warning("observed load: could not take the sync lease, scraping anyway: %s", e)
            return True

    async def run_once(self) -> int:
        """Scrape every live backend if this pod holds the lease. Returns how many were published."""
        if not await self._leads():
            return 0
        backends: Final = self.backends()
        _crash_marks.mark(f"observed_load_sync backends={len(backends)}")
        results: Final = await asyncio.gather(*(self._sync(key, base) for key, base in backends))
        return sum(results)

    async def _sync(self, load_key: str, api_base: str) -> int:
        url: Final = metrics_url(api_base)
        if url is None:
            return 0
        try:
            text: Final = await self._fetch(url, self.settings.observed_load_timeout)
        except _FETCH_FAILURES as e:
            self._log_failure(load_key, url, e)
            return 0
        observed: Final = parse_observed_load(text, self.settings.observed_load_waiting_weight)
        if observed is None:
            self._log_failure(load_key, url, "no vLLM or SGLang load metrics")
            return 0
        await self._store.publish(observed_load_key(load_key), observed.load, self.settings.observed_load_ttl)
        return 1

    def _log_failure(self, load_key: str, url: str, error: object) -> None:
        now: Final = self._clock()
        if now - self._last_failure_log.get(load_key, -_FAILURE_LOG_INTERVAL_SECONDS) < _FAILURE_LOG_INTERVAL_SECONDS:
            return
        self._last_failure_log = MappingProxyType({**self._last_failure_log, load_key: now})
        verbose_router_logger.warning("observed load: scraping %s for %s failed: %s", url, load_key, error)

    async def _run_forever(self) -> None:
        while True:
            _ = await self.run_once()
            await asyncio.sleep(self.settings.observed_load_poll_interval)

    def ensure_running(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.get_running_loop().create_task(self._run_forever())

    async def stop(self) -> None:
        """Stop scraping and hand the lease back, so another pod takes over at once."""
        task: Final = self._task
        self._task = None
        if task is not None:
            _ = task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        try:
            await self._store.release(self._owner)
        except store_failures() as e:
            verbose_router_logger.warning("observed load: could not release the sync lease: %s", e)


async def fetch_metrics(url: str, timeout: float) -> str:
    async with httpx.AsyncClient(verify=scrape_ssl_context(), timeout=timeout) as client:
        response: Final = await client.get(url, headers={"User-Agent": "litellm-sticky-weighted"})
        _ = response.raise_for_status()
        return response.text
