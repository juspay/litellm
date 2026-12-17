"""Prometheus metrics for ``sticky-least-busy`` and ``sticky-least-busy-weighted``, under the fork's names
and labels so existing dashboards keep working. Each strategy has its own metric names."""

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias
from urllib.parse import urlparse, urlunparse

if TYPE_CHECKING:
    from prometheus_client import Counter as PrometheusCounter
    from prometheus_client import Gauge

Decision: TypeAlias = Literal["sticky", "override", "least_busy"]
_STRATEGY: Final = "consistent_hashing"


@dataclass(frozen=True, slots=True)
class _Instruments:
    decisions: "PrometheusCounter"
    seen_load: "Gauge"
    fallbacks: "PrometheusCounter"


_LabelSet: TypeAlias = tuple[str, str, str, str, str, str]


class _BackendInfoLabels:
    """The backend label sets last published per model group, so a backend that leaves a group stops
    being reported for it."""

    def __init__(self) -> None:
        self._lock: Final = threading.Lock()
        self._by_group: Mapping[str, frozenset[_LabelSet]] = MappingProxyType({})

    def replace(
        self, model_group: str, current: frozenset[_LabelSet]
    ) -> tuple[frozenset[_LabelSet], frozenset[_LabelSet]]:
        """The label sets that are new for the group and the ones that left it."""
        with self._lock:
            previous: Final = self._by_group.get(model_group, frozenset())
            self._by_group = MappingProxyType({**self._by_group, model_group: current})
        return current - previous, previous - current


@dataclass(frozen=True, slots=True)
class BackendInfo:
    deployment_id: str
    litellm_model: str | None
    api_base: str | None
    load_key: str


@dataclass(frozen=True, slots=True)
class _WeightedInstruments:
    backend_info: "Gauge"
    backend_info_labels: _BackendInfoLabels
    weight: "Gauge"
    normalized_load: "Gauge"
    healthy_count: "Gauge"
    reference_load: "Gauge"
    threshold_load: "Gauge"
    effective_threshold: "Gauge"


@dataclass(frozen=True, slots=True)
class Snapshot:
    """What one weighted pick saw: per-deployment weights and normalized loads, and the group's
    reference load, overload threshold and the imbalance threshold chosen for its size."""

    weights: tuple[float, ...]
    normalized_loads: tuple[float, ...]
    reference_load: float
    threshold_load: float
    effective_threshold: float


@cache
def _instruments(weighted: bool) -> _Instruments | None:
    try:
        # prometheus-client ships only in the proxy-runtime extra, so a plain litellm[proxy] install lands here
        from prometheus_client import Counter, Gauge
    except ImportError:
        return None
    prefix: Final = "litellm_sticky_weighted_routing" if weighted else "litellm_sticky_routing"
    return _Instruments(
        decisions=Counter(
            f"{prefix}_decisions_total",
            "Routing decisions made by sticky-least-busy strategy",
            ["model_group", "deployment_id", "decision", "strategy"],
        ),
        seen_load=Gauge(
            f"{prefix}_redis_count",
            "Redis in-flight count per deployment as seen by routing at decision time",
            ["model_group", "deployment_id"],
            multiprocess_mode="livemax",
        ),
        fallbacks=Counter(
            f"{prefix}_fallback_total",
            "Fallback events in sticky routing",
            ["model_group", "reason", "strategy"],
        ),
    )


@cache
def _weighted_instruments() -> _WeightedInstruments | None:
    try:
        from prometheus_client import Gauge
    except ImportError:
        return None
    return _WeightedInstruments(
        backend_info=Gauge(
            "litellm_sticky_weighted_backend_info",
            "Backend identity metadata for sticky weighted routing",
            ["model_group", "deployment_id", "litellm_model", "api_base", "load_key", "load_key_source"],
            multiprocess_mode="livemax",
        ),
        backend_info_labels=_BackendInfoLabels(),
        weight=Gauge(
            "litellm_sticky_weighted_deployment_weight",
            "Configured capacity weight used by the weighted sticky router",
            ["model_group", "deployment_id"],
            multiprocess_mode="livemax",
        ),
        normalized_load=Gauge(
            "litellm_sticky_weighted_normalized_load",
            "Capacity-normalized load used by the weighted sticky router",
            ["model_group", "deployment_id"],
            multiprocess_mode="livemax",
        ),
        healthy_count=Gauge(
            "litellm_sticky_weighted_healthy_deployments_count",
            "Healthy deployments available to the weighted sticky router",
            ["model_group"],
            multiprocess_mode="livemax",
        ),
        reference_load=Gauge(
            "litellm_sticky_weighted_reference_load",
            "Reference load used for weighted sticky overload decisions",
            ["model_group"],
            multiprocess_mode="livemax",
        ),
        threshold_load=Gauge(
            "litellm_sticky_weighted_threshold_load",
            "Load threshold above which a sticky deployment is overridden",
            ["model_group"],
            multiprocess_mode="livemax",
        ),
        effective_threshold=Gauge(
            "litellm_sticky_weighted_effective_imbalance_threshold",
            "Effective imbalance threshold chosen for a model group by healthy deployment count",
            ["model_group"],
            multiprocess_mode="livemax",
        ),
    )


def record_decision(
    weighted: bool,
    model_group: str,
    deployment_ids: Sequence[str],
    loads: Sequence[int],
    picked: int,
    decision: Decision,
) -> None:
    instruments: Final = _instruments(weighted)
    if instruments is None:
        return
    for deployment_id, load in zip(deployment_ids, loads, strict=True):
        instruments.seen_load.labels(model_group, deployment_id).set(load)
    instruments.decisions.labels(model_group, deployment_ids[picked], decision, _STRATEGY).inc()


def record_weighted_snapshot(model_group: str, deployment_ids: Sequence[str], snapshot: Snapshot) -> None:
    instruments: Final = _weighted_instruments()
    if instruments is None:
        return
    for deployment_id, weight, load in zip(deployment_ids, snapshot.weights, snapshot.normalized_loads, strict=True):
        instruments.weight.labels(model_group, deployment_id).set(weight)
        instruments.normalized_load.labels(model_group, deployment_id).set(load)
    instruments.healthy_count.labels(model_group).set(len(deployment_ids))
    instruments.reference_load.labels(model_group).set(snapshot.reference_load)
    instruments.threshold_load.labels(model_group).set(snapshot.threshold_load)
    instruments.effective_threshold.labels(model_group).set(snapshot.effective_threshold)


def load_key_source(load_key: str) -> str:
    """Where a load key came from, in the fork's label values."""
    if load_key.startswith("explicit:"):
        return "explicit"
    if load_key.startswith("backend:"):
        return "backend_model_api_base"
    return "deployment_id"


def api_base_label(api_base: str | None) -> str:
    """``scheme://host[:port]/path`` without a trailing slash, so one backend reads the same however its
    api_base was written."""
    if not api_base:
        return "unknown"
    parsed: Final = urlparse(api_base if "://" in api_base else f"http://{api_base}")
    if not parsed.scheme or parsed.hostname is None:
        return api_base
    host: Final = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    netloc: Final = host if parsed.port is None else f"{host}:{parsed.port}"
    return urlunparse((parsed.scheme, netloc, parsed.path.rstrip("/"), "", "", ""))


def _label_set(model_group: str, backend: BackendInfo) -> _LabelSet:
    return (
        model_group or "unknown",
        backend.deployment_id or "unknown",
        backend.litellm_model or "unknown",
        api_base_label(backend.api_base),
        backend.load_key,
        load_key_source(backend.load_key),
    )


def record_backend_info(model_group: str, backends: Sequence[BackendInfo]) -> None:
    instruments: Final = _weighted_instruments()
    if instruments is None:
        return
    current: Final = frozenset(_label_set(model_group, backend) for backend in backends)
    added, removed = instruments.backend_info_labels.replace(model_group, current)
    for labels in removed:
        instruments.backend_info.remove(*labels)
    for labels in added:
        instruments.backend_info.labels(*labels).set(1)


def record_unreadable_shared_counts(weighted: bool, model_group: str) -> None:
    instruments: Final = _instruments(weighted)
    if instruments is None:
        return
    instruments.fallbacks.labels(model_group, "redis_unavailable", _STRATEGY).inc()
